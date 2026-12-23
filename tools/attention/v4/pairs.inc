  using namespace attention;
#if ATTENTION_CFU
  extern FILE* vectors;
  extern bool record;
  vectors=std::fopen("vectors.txt","w");
  require(vectors, -23);
  record=true;
  require(packed::issue<0>(0,0)==0x4e340001u,-24);
#endif
  // norm_test prepares both unsliced tail chains too. Skip these as before.
  for(int chain=0;chain<kChains;++chain) {
    if (chain == 14 || chain == 15) continue;
    const auto& c=chains[chain];
    for(int g=0;g<c.groups;++g)
      for(int i=0;i<256;++i)
        require(c.gains[i][g]==multiply(*c.mul[0],i-128,c.gamma[g]), chain, g);
#if ATTENTION_CFU
    require(c.packed_ok,chain);
    record=true;
    c.load_params();
#endif
    for(unsigned j=0;j<256;++j) for(unsigned i=0;i<256;i+=4) {
      uint32_t expected[4]={};
      int8_t xs[4],ys[4];
      for(unsigned k=0;k<4;++k) {
        const int x=xs[k]=int8_t(i+k);
        const int y=ys[k]=int8_t(j+73*k);
        const int8_t wanted[]={c.residual(x,y),multiply(*c.mul[1],x,y),c.sub(x,y),c.add(x,y)};
#if !ATTENTION_CFU
        const int8_t actual[]={c.plus[x+128][y+128],c.signal[y+128][x+128],
                               c.offset[y+128][x+128],c.finish[x+128][y+128]};
        require(!std::memcmp(actual,wanted,4),chain,i+j*256+k);
#endif
        for(int l=0;l<4;++l) expected[l] |= uint32_t(uint8_t(wanted[l])) << (8*k);
      }
#if ATTENTION_CFU
      record = FULL_VECTOR_SET || ((i/4)==(j%64) || j==0 || j==127 || j==128 || j==255);
      const uint32_t a=packed::load(xs), b=packed::load(ys);
      const uint32_t result[]={packed::issue<8>(a,b),packed::issue<9>(a,b),
                               packed::issue<10>(a,b),packed::issue<11>(a,b)};
      require(!std::memcmp(result,expected,sizeof result),chain,i+j*256);
#endif
    }
    std::printf("chain=%d gains=%d all binary pairs OK\n",chain,c.groups);
  }
#if ATTENTION_CFU
  require(std::fclose(vectors)==0,-25);
#endif
  std::printf("PASS CFU=%d %dx4x65536 pairs checked against scalar and original kernels\n",
              ATTENTION_CFU, 14 + kEmbeddingChains);
}
#if ATTENTION_CFU
FILE* vectors;
bool record;
void attention::packed::trace(unsigned op, uint32_t a, uint32_t b, uint32_t result) {
  if (record) std::fprintf(vectors,"%02x %08x %08x %08x\n",op,a,b,result);
}
#endif
