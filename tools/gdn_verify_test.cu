#define main qwenox_real_main
#include "qwenox.cpp"
#undef main
#include <random>
#include <cstring>

int main() {
  CK(hipSetDevice(0));
  std::mt19937 rng(718);
  std::uniform_real_distribution<float> rnd(-1.f, 1.f);
  constexpr size_t NS = 48 * 128 * 128;
  float *x, *ref, *got, *s0, *sr, *sg, *g, *b, *ws;
  CK(hipMalloc(&x, 65*10240*4)); CK(hipMalloc(&ref, 65*10240*4));
  CK(hipMalloc(&got, 65*10240*4));
  CK(hipMalloc(&s0, NS*4)); CK(hipMalloc(&sr, NS*4)); CK(hipMalloc(&sg, NS*4));
  CK(hipMalloc(&g, 65*48*4)); CK(hipMalloc(&b, 65*48*4));
  CK(hipMalloc(&ws, (size_t)2*48*GDN_SPLIT_WS_FLOATS*4));
  float *r2, *s2;
  CK(hipMalloc(&r2, 65*10240*4)); CK(hipMalloc(&s2, NS*4));
  std::vector<float> hx(65*10240), hs(NS), hg(65*48), hb(65*48);
  for (float& v:hx) v=rnd(rng);
  for (float& v:hs) v=.1f*rnd(rng);
  for (float& v:hg) v=-.2f*(1.f+rnd(rng));
  for (float& v:hb) v=.5f*(1.f+rnd(rng));
  CK(hipMemcpy(x,hx.data(),hx.size()*4,hipMemcpyHostToDevice));
  CK(hipMemcpy(s0,hs.data(),hs.size()*4,hipMemcpyHostToDevice));
  CK(hipMemcpy(g,hg.data(),hg.size()*4,hipMemcpyHostToDevice));
  CK(hipMemcpy(b,hb.data(),hb.size()*4,hipMemcpyHostToDevice));
  k_l2norm_qk_b<<<dim3(16,65),128>>>(x,128,1.f/sqrtf(128.f),10240,16);
  auto init=[&](float* dst,float* state,int P){
    CK(hipMemcpyAsync(dst,x,(size_t)P*10240*4,hipMemcpyDeviceToDevice));
    CK(hipMemcpyAsync(state,s0,NS*4,hipMemcpyDeviceToDevice));
  };
  auto old=[&](int P){
    k_gdn_intra<GDN_NT_INTRA><<<dim3((P+63)/64,48),GDN_NT_INTRA>>>(ref,g,b,ws,P,10240);
    k_gdn_inter_strip<<<dim3(4,48),GDN_NT_STRIP>>>(ref,sr,ref,ws,P,10240);
  };
  auto fast=[&](int P){k_gdn_verify<<<48,512>>>(got,g,b,sg,got,P,10240);};
  auto sequential=[&](int P){for(int t=0;t<P;++t){
    float* row=ref+(size_t)t*10240;
    k_gdn_step<<<48,512>>>(row,row+2048,row+4096,g+t*48,b+t*48,sr,row+4096,128,128,48,16);
  }};
  // Multi-step sequential reference run of the retained LDS kernel, on an
  // independent buffer/state, bit-compared against the register k_gdn_step.
  auto sequential_lds=[&](int P){for(int t=0;t<P;++t){
    float* row=r2+(size_t)t*10240;
    k_gdn_step_lds<<<48,512>>>(row,row+2048,row+4096,g+t*48,b+t*48,s2,row+4096,128,128,48,16);
  }};
  std::vector<float> hr(65*10240),ho(65*10240),rs(NS),gs(NS);
  std::vector<float> hr2(65*10240),rs2(NS);
  int failures=0;
  for(int P: {1,2,4,8,9,16,17,32,33,64,65}) {
    init(ref,sr,P); init(got,sg,P); init(r2,s2,P);
    sequential(P); sequential_lds(P); fast(P);
    CK(hipMemcpy(hr.data(),ref,(size_t)P*10240*4,hipMemcpyDeviceToHost));
    CK(hipMemcpy(ho.data(),got,(size_t)P*10240*4,hipMemcpyDeviceToHost));
    CK(hipMemcpy(rs.data(),sr,NS*4,hipMemcpyDeviceToHost));
    CK(hipMemcpy(gs.data(),sg,NS*4,hipMemcpyDeviceToHost));
    CK(hipMemcpy(hr2.data(),r2,(size_t)P*10240*4,hipMemcpyDeviceToHost));
    CK(hipMemcpy(rs2.data(),s2,NS*4,hipMemcpyDeviceToHost));
    double oe=0,se=0; bool finite=true;
    for(int t=0;t<P;++t) for(int i=4096;i<10240;++i){
      size_t at=(size_t)t*10240+i;
      finite &= std::isfinite(ho[at]);
      oe=std::max(oe,(double)fabsf(hr[at]-ho[at]));
    }
    for(size_t i=0;i<NS;++i){finite &= std::isfinite(gs[i]); se=std::max(se,(double)fabsf(rs[i]-gs[i]));}
    int seqld=memcmp(hr.data(),hr2.data(),(size_t)P*10240*4)==0 &&
              memcmp(rs.data(),rs2.data(),NS*4)==0;
    bool pass=finite&&oe<2e-6&&se<2e-6&&seqld;
    failures+=!pass;
    hipEvent_t start,end; CK(hipEventCreate(&start)); CK(hipEventCreate(&end));
    auto bench=[&](bool optimized){
      for(int w=0;w<3;++w){init(optimized?got:ref,optimized?sg:sr,P); if(optimized)fast(P);else old(P);}
      float sum=0;
      for(int rep=0;rep<20;++rep){
        init(optimized?got:ref,optimized?sg:sr,P);
        CK(hipEventRecord(start)); if(optimized)fast(P);else old(P);
        CK(hipEventRecord(end)); CK(hipEventSynchronize(end));
        float ms; CK(hipEventElapsedTime(&ms,start,end)); sum+=ms;
      }
      return sum/20;
    };
    float prev=bench(false), now=bench(true);
    printf("P=%d %s output_abs=%.3g state_abs=%.3g lds_seq=%d split=%.4fms recurrent=%.4fms speedup=%.2fx\n",P,pass?"PASS":"FAIL",oe,se,seqld,prev,now,prev/now);
    fflush(stdout);
    CK(hipEventDestroy(start));CK(hipEventDestroy(end));
  }

  // ---- WP-2: register k_gdn_step vs retained k_gdn_step_lds, bitwise ----
  // Both run the same single row (P=1) with out aliasing v in place; final S
  // and out must match byte-for-byte on random inputs, then time both.
  {
    constexpr int NTRIAL = 6, NREP = 50;
    constexpr size_t OCNT = 48 * 128;  // out floats per step
    float *d_lrow, *d_rrow, *d_ls, *d_rs, *d_tg, *d_tb;
    CK(hipMalloc(&d_lrow, 10240 * 4)); CK(hipMalloc(&d_rrow, 10240 * 4));
    CK(hipMalloc(&d_ls, NS * 4)); CK(hipMalloc(&d_rs, NS * 4));
    CK(hipMalloc(&d_tg, 48 * 4)); CK(hipMalloc(&d_tb, 48 * 4));
    std::vector<float> hrow(10240), hs2(NS), hg2(48), hb2(48);
    std::vector<float> hls(NS), hrs(NS), hlo(OCNT), hro(OCNT);
    std::mt19937 trng(0x57503242);
    auto frand = [&](float a, float b) {
      return std::uniform_real_distribution<float>(a, b)(trng);
    };
    auto reset2 = [&](float* row, float* s) {
      CK(hipMemcpyAsync(row, hrow.data(), hrow.size() * 4, hipMemcpyHostToDevice));
      CK(hipMemcpyAsync(s, hs2.data(), hs2.size() * 4, hipMemcpyHostToDevice));
      CK(hipMemcpyAsync(d_tg, hg2.data(), 48 * 4, hipMemcpyHostToDevice));
      CK(hipMemcpyAsync(d_tb, hb2.data(), 48 * 4, hipMemcpyHostToDevice));
    };
    int same_s = 1, same_o = 1;
    for (int trial = 0; trial < NTRIAL; ++trial) {
      for (float& v : hrow) v = frand(-1.f, 1.f);
      for (float& v : hs2) v = .1f * frand(-1.f, 1.f);
      for (float& v : hg2) v = -.2f * (1.f + frand(0.f, 1.f));
      for (float& v : hb2) v = .5f * (1.f + frand(0.f, 1.f));
      for (int hh = 0; hh < 16; ++hh) {  // unit-l2 q and k columns, as in prod
        for (float* base : {hrow.data(), hrow.data() + 2048}) {
          float* p = base + hh * 128, n = 0.f;
          for (int j = 0; j < 128; ++j) n += p[j] * p[j];
          n = n > 0.f ? 1.f / sqrtf(n) : 1.f;
          for (int j = 0; j < 128; ++j) p[j] *= n;
        }
      }
      reset2(d_lrow, d_ls);
      reset2(d_rrow, d_rs);
      k_gdn_step_lds<<<48, 512>>>(d_lrow, d_lrow + 2048, d_lrow + 4096, d_tg, d_tb,
                                  d_ls, d_lrow + 4096, 128, 128, 48, 16);
      k_gdn_step<<<48, 512>>>(d_rrow, d_rrow + 2048, d_rrow + 4096, d_tg, d_tb,
                              d_rs, d_rrow + 4096, 128, 128, 48, 16);
      CK(hipMemcpy(hls.data(), d_ls, NS * 4, hipMemcpyDeviceToHost));
      CK(hipMemcpy(hrs.data(), d_rs, NS * 4, hipMemcpyDeviceToHost));
      CK(hipMemcpy(hlo.data(), d_lrow + 4096, OCNT * 4, hipMemcpyDeviceToHost));
      CK(hipMemcpy(hro.data(), d_rrow + 4096, OCNT * 4, hipMemcpyDeviceToHost));
      if (memcmp(hls.data(), hrs.data(), NS * 4) != 0) same_s = 0;
      if (memcmp(hlo.data(), hro.data(), OCNT * 4) != 0) same_o = 0;
    }
    failures += !(same_s && same_o);

    hipEvent_t b0, b1;
    CK(hipEventCreate(&b0)); CK(hipEventCreate(&b1));
    auto bench_step = [&](float* row, float* s, bool lds) {
      for (int w = 0; w < 5; ++w) {
        reset2(row, s);
        if (lds)
          k_gdn_step_lds<<<48, 512>>>(row, row + 2048, row + 4096, d_tg, d_tb, s,
                                      row + 4096, 128, 128, 48, 16);
        else
          k_gdn_step<<<48, 512>>>(row, row + 2048, row + 4096, d_tg, d_tb, s,
                                  row + 4096, 128, 128, 48, 16);
      }
      CK(hipStreamSynchronize(0));
      float sum = 0.f;
      for (int rep = 0; rep < NREP; ++rep) {
        reset2(row, s);
        CK(hipEventRecord(b0));
        if (lds)
          k_gdn_step_lds<<<48, 512>>>(row, row + 2048, row + 4096, d_tg, d_tb, s,
                                      row + 4096, 128, 128, 48, 16);
        else
          k_gdn_step<<<48, 512>>>(row, row + 2048, row + 4096, d_tg, d_tb, s,
                                  row + 4096, 128, 128, 48, 16);
        CK(hipEventRecord(b1)); CK(hipEventSynchronize(b1));
        float ms; CK(hipEventElapsedTime(&ms, b0, b1)); sum += ms;
      }
      return sum / NREP;
    };
    float lds_ms = bench_step(d_lrow, d_ls, true);
    float reg_ms = bench_step(d_rrow, d_rs, false);
    printf("WP2: S_bitmatch=%d out_bitmatch=%d (trials=%d) lds=%.4fms reg=%.4fms speedup=%.3fx\n",
           same_s, same_o, NTRIAL, lds_ms, reg_ms, lds_ms / reg_ms);
    fflush(stdout);
    CK(hipEventDestroy(b0)); CK(hipEventDestroy(b1));
    CK(hipFree(d_lrow)); CK(hipFree(d_rrow)); CK(hipFree(d_ls));
    CK(hipFree(d_rs)); CK(hipFree(d_tg)); CK(hipFree(d_tb));
  }
  CK(hipFree(r2)); CK(hipFree(s2));
  return failures?1:0;
}
