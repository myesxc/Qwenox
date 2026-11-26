# B 版长请求保活与缓存续算（2026-11-25）

本补丁用于 `Qwenox-merged-20261123` 的 Windows B 版。运行配置为 1,048,576 上下文、Q8 K/V、4096 预填充分段、YaRN 4、单槽和 `DECODE_PF=0`。

原生 `/v1/responses` 在排队或预填充没有文本输出时，每约 15 秒发出有效的 `response.in_progress` SSE 事件。事件保持同一 response ID 和连续 sequence number，正常数据发送会刷新计时；请求完成、失败或客户端断开后结束保活。引擎已有的首次 token 1800 秒截止时间、后续读取 300 秒截止时间和取消 ACK 截止时间仍适用。

CC Switch 的 HGN provider 使用 `meta.apiFormat=openai_responses` 透传原生事件。`tools/ccswitch_hgn_responses.py` 仅更新这个 provider 的格式字段，校验其模型和本机 B 地址，保留当前其他 metadata、凭据和 provider 选择。记录的 metadata SHA256 用于追溯；回滚从当前 metadata 出发恢复格式字段，以保留后续其他字段的修改。

原生工具定义支持 namespace 和 custom。命名空间传到模型模板时使用限定名，输出和历史重放恢复 `name` 与 `namespace`。custom 的原始文本在后端使用单个字符串参数 `input`，输出恢复为 `custom_tool_call`；流式输出在完整工具参数解析后发出原始 input 的 delta/done。历史调用在本轮工具为空、未提供或已更换时仍可重放；本轮命名 `tool_choice` 继续按当前工具定义校验。工具输入在映射层保留原始 UTF-8 字节，后续分词沿用原有 NFC 规范化。

预填充每推进约 65,536 个新 token 或经过 60 秒，在完整分段边界保存 RAM 检查点。取消发生时尽量保存最新完整边界；MTP 状态必须与 `pos-1` 同步，晚到的取消无法安全保存该边界时，使用已有检查点。重新提交时仍需严格匹配 token 前缀和原有图片/RoPE 条件。检查点保存实际 GPU KV 页和循环状态，分词缓存命中与 GPU KV 命中应分别判断。

RAM 检查点总数仍为 8，其中最多一个长输入前缀优先保留。较短请求先淘汰普通 LRU 点；KV 页池不足时也可最终淘汰优先点并记录原因。完整 prompt 和生成阶段的工具边界正常保存，但不会替换同一输入重试所需的前缀点。新的快照捕获成功后才替换旧点，所有被删除的检查点释放其 KV 页引用。

配置键写在 `service.conf`，由 `start_decode_win.cmd` / `start_decode_win.ps1` 传给引擎：

| 配置键 | 当前值 | 含义 |
|---|---:|---|
| `PREFILL_RESUME` | `1` | 开启预填充途中保存；`0` 关闭 |
| `PREFILL_RESUME_STEP` | `65536` | 新进度 token 间隔；`0` 只使用时间间隔 |
| `PREFILL_RESUME_MS` | `60000` | 毫秒间隔；`0` 只使用 token 间隔 |
| `RCKPT_RESUME_MIN` | `65536` | 优先保留的最低长度；`0` 恢复普通 LRU |

候选构建为 `build/qwenox-api-stall-fix.exe` 与 `build/qwenox-engine-stall-fix.exe`。`tools/stall_fix_manifest.py` 记录源码与候选文件哈希；`tools/install_stall_fix.ps1` 无参数只检查，`-Apply` 在精确 B API/引擎路径及 HTTP/行协议都空闲时替换程序，重新启动并切换 HGN 原生格式。原程序、PDB、配置和启动器保存在 `backups/stall-fix-20261125/`，失败时尝试自动恢复。

安装脚本会自动请求托管引擎启动，并等待 API 的 INFO 元数据与 1M 单槽配置一致。引擎刚开始监听、API 尚未同步 KV 池信息时最多额外等待 20 秒；同步后再进行配置与空闲检查。

完整回滚命令为在 B 目录执行 `powershell -NoProfile -File tools/install_stall_fix.ps1 -Rollback`。手动回滚会核对配置是否仍为本次安装版本或原备份版本；如之后修改过配置，应先保留这些新修改。回滚后继续通过 `start_decode_win.cmd` 启动。

验证材料位于 `logs/stall-fix-20261125/`：CPU 策略和工具映射检查、API mock 回归、旧版本 decode 基线、新 B 长文取消/恢复回归、真实 CC Switch 原生事件流，以及 GPU 专用/共享内存采样。实际验收结果见该目录的最终报告。
