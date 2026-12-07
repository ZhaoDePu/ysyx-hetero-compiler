/* Linux transport for the signed Wave 5B official MTP plans. Included by
 * linux.c so chat and board share one implementation and the cbuf lease. */
#define P5M2_BUILD UINT32_C(0x821f0f6b)
#define P6A_BUILD UINT32_C(0x1d307077)
#define SHORTLIST 16384u
#define QWEN_EOS 248044u
#define QWEN_IM_END 248046u
#define TAP_BLOCK 1536u
#define EMBED_BLOCK 768u

struct official {
    struct linux_io *io;
    struct g44_board *target;
    struct g48_layout layout;
    struct g48_pfx pfx;
    struct mtp_plans target_plans;
    struct g3_program target_one,companion[2];
    uint8_t one_image[G3_MAX_IMAGE],companion_image[2][G3_MAX_IMAGE];
    uint32_t ids[SHORTLIST];
    uint32_t history,trial_pos;
    unsigned tap_slot,kv_bank;
    int native_kv;
    uint64_t cycles,repair_ns;
    struct mtp_control control;
    int last_spec;
    int enabled;
};

static int official_build(uint32_t caps,uint32_t build,unsigned m)
{
    if(build==P6A_BUILD)
        return (caps&G3_CAP_GQA_KV_ONLY) && g48_enabled(caps,build,P6A_BUILD,m);
    return !(caps&G3_CAP_GQA_KV_ONLY) && g48_enabled(caps,build,P5M2_BUILD,m);
}

static unsigned effective_mtp(const struct options *o,uint32_t caps,uint32_t build)
{
    if(o->mtp_mode==MTP_OFF) return 1;
    unsigned m=o->mtp;
    if(!m && !o->drafts && !o->input && !o->fp16 &&
       (o->draft==DRAFT_AUTO || o->draft==DRAFT_MTP) &&
       official_build(caps,build,2)) m=2;
    return supported_mtp(m,caps,o->draft);
}

static int signed_official(const struct options *o,struct linux_io *io,unsigned m)
{
    const uint32_t build=read_reg(io,G44_BUILD);
    return !o->input && !o->drafts && !o->fp16 &&
           (o->draft==DRAFT_AUTO || o->draft==DRAFT_MTP) &&
           (!o->p5m2_build || o->p5m2_build==build) && official_build(read_reg(io,G44_CAPS),build,m);
}

static int asset(char path[4096],const char *dir,const char *name)
{
    const int n=snprintf(path,4096,"%s/%s",dir,name);
    return n>0 && n<4096?0:-1;
}

static int official_store(void *ctx,const uint8_t data[64])
{
    struct official *o=ctx;
    const uint64_t before=monotonic_ns();
    const int rc=pool_transfer(o->io,o->layout.region[G48_PFX_PAGE].addr-o->io->pool.address,
                               64,POOL_WRITE,(void *)data,NULL);
    o->io->host_sync_ns+=monotonic_ns()-before;
    return rc;
}

static int official_clear(struct official *o)
{
    for(unsigned i=0;i<G48_REGIONS;i++){
        if(i>=G48_W4 && i<=G48_AUX) continue;
        const struct g44_span span=o->layout.region[i];
        if(pool_transfer(o->io,span.addr-o->io->pool.address,span.size,POOL_ZERO,NULL,NULL))
            return -1;
    }
    o->pfx.active=0;
    o->target->bank=0;
    o->tap_slot=0;
    o->kv_bank=0;
    o->trial_pos=0;
    o->history=0;
    const enum mtp_policy policy=o->control.policy;
    o->control=(struct mtp_control){.policy=policy,.p6a=o->native_kv};
    return 0;
}

static int official_read_program(struct official *o,const char *path,unsigned i)
{
    struct g3_program *p=&o->companion[i];
    uint8_t *b=o->companion_image[i];
    size_t n;
    if(read_file(path,b,G3_MAX_IMAGE,&n) || g44_parse(p,b,n,o->target->caps) ||
       p->m!=1 || p->flags || p->commands!=(i?9u:16u) ||
       b[64]!=3 || b[65]!=5 || le32(b+72)!=o->io->hidden ||
       le32(b+76)!=2*o->io->hidden || le32(b+88)!=(TAP_BLOCK<<16|EMBED_BLOCK) ||
       le32(b+92)!=(24u<<16|1280u)) return -1;
    if(i){
        const uint8_t *gqa=b+64+7*32;
        if(b[64+6*32]!=3 || b[65+6*32]!=4 || gqa[0]!=4 ||
           gqa[1]!=(unsigned)o->native_kv || le32(gqa+8)!=8 ||
           (gqa[7]>>4)!=1 || b[64+8*32]!=6 || (b[71+8*32]>>4)!=1) return -1;
    }
    for(unsigned j=0;j<le32(b+12);j++){
        const uint8_t *r=b+le32(b+20)+j*16;
        const uint64_t w=le32(r),meta=le32(r+4),oc=le32(r+8),k=le32(r+12);
        const uint64_t groups=oc/16*(k/64);
        if(w%4096 || meta%8 || !oc || oc%16 || !k || k%256 ||
           w+groups*512>o->layout.region[G48_W4].size ||
           meta+groups*40>o->layout.region[G48_META].size) return -1;
    }
    return 0;
}

static int official_taps(const struct g3_program *p,const struct g3_program *legacy)
{
    if(p->commands!=legacy->commands+1 || p->m!=legacy->m || p->flags!=legacy->flags)
        return -1;
    const size_t old=le32(legacy->bytes+20),at=le32(p->bytes+20);
    const uint8_t *tap=p->bytes+at-64;
    const uint8_t *barrier=p->bytes+at-32,*old_barrier=legacy->bytes+old-32;
    if(at>0x3280 || p->size-at!=legacy->size-old ||
       memcmp(p->bytes+64,legacy->bytes+64,old-96) ||
       memcmp(p->bytes+at,legacy->bytes+old,p->size-at) ||
       memcmp(barrier,old_barrier,4) || memcmp(barrier+6,old_barrier+6,26) ||
       (le32(barrier+4)&65535u)!=(1u<<(tap[3]&15u)) ||
       tap[0]!=3 || tap[1]!=6 || tap[2]!=255 ||
       (le32(tap+24)!=256 && le32(tap+24)!=768) ||
       le32(tap+28)!=(24u<<16|TAP_BLOCK)) return -1;
    return 0;
}

static int official_open(struct official *o,struct linux_io *io,struct g44_board *b,
                         const struct options *options,const struct mtp_plans *legacy,unsigned max_m)
{
    char dir[4096],path[4096],aux[64];
    const char *program=options->program;
    const char *slash=strrchr(program,'/');
    const size_t len=slash?(size_t)(slash-program):0;
    uint64_t sizes[3],used=0;
    size_t n;
    o->io=io;
    o->target=b;
    o->control.policy=options->mtp_mode;
    o->native_kv=(b->caps&G3_CAP_GQA_KV_ONLY)!=0;
    if(options->official_dir){
        if(strlen(options->official_dir)>=sizeof(dir)) return -1;
        strcpy(dir,options->official_dir);
    }else{
        if(len+sizeof("/official-16k")>sizeof(dir)) return -1;
        if(len){
            memcpy(dir,program,len);
            strcpy(dir+len,"/official-16k");
        }else strcpy(dir,"official-16k");
    }
    const int aux_len=snprintf(aux,sizeof(aux),"draft-ctx%u.aux",io->max_ctx);
    if(aux_len<0 || (size_t)aux_len>=sizeof(aux)) return -1;
    const char *files[3]={"draft.w4","draft.meta",aux};
    for(unsigned i=0;i<3;i++) if(asset(path,dir,files[i]) || file_size(path,&sizes[i])) return -1;
    for(unsigned i=0;i<G44_REGIONS;i++)
        if(io->offset[i]+io->size[i]>used) used=io->offset[i]+io->size[i];
    if(g48_layout(&o->layout,io->pool.address,io->pool.size,used,io->max_ctx,
                   sizes[0],sizes[1],sizes[2])) return -1;
    if(asset(path,dir,"global-id.u32") || read_file(path,(uint8_t *)o->ids,sizeof(o->ids),&n) ||
       n!=sizeof(o->ids)) return -1;
    for(unsigned i=0;i<SHORTLIST;i++)
        if(o->ids[i]>=G3_VOCAB || (i && o->ids[i-1]>=o->ids[i])) return -1;
    if(asset(path,dir,(legacy->by_m[1]->flags&1u)?"tap-dual-m1.g3mc.bin":"tap-single-m1.g3mc.bin") ||
       read_file(path,o->one_image,sizeof(o->one_image),&n) ||
       g44_parse(&o->target_one,o->one_image,n,b->caps) ||
       load_mtp_plans(&o->target_plans,&o->target_one,path,max_m,b->caps)) return -1;
    for(unsigned m=1;m<=max_m;m++)
        if(official_taps(o->target_plans.by_m[m],legacy->by_m[m])) return -1;
    if(asset(path,dir,"draft.g3mc.bin") || official_read_program(o,path,0) ||
       asset(path,dir,o->native_kv?"repair-kv-only.g3mc.bin":"repair.g3mc.bin") || official_read_program(o,path,1)) return -1;
    uint8_t header[64];
    if(asset(path,dir,aux) || aux_header(path,header) || le32(header+16)!=io->hidden ||
       le32(header+44)!=io->max_ctx) return -1;
    for(unsigned i=0;i<3;i++){
        const struct g44_span span=o->layout.region[G48_W4+i];
        if(asset(path,dir,files[i])) return -1;
        FILE *f=fopen(path,"rb");
        if(!f) return -1;
        const int bad=pool_transfer(io,span.addr-io->pool.address,span.size,POOL_FILE,NULL,f);
        if(fclose(f) || bad) return -1;
    }
    const struct g44_span banks[3]={b->regions[G44_STATE0],b->regions[G44_STATE1],
                                    o->layout.region[G48_SNAPSHOT]};
    if(g48_open(&o->pfx,b,banks,o->layout.region[G48_PFX_PAGE].addr,official_store,o) ||
       official_clear(o)) return -1;
    o->enabled=1;
    return 0;
}

static int official_staged(void *ctx,const uint32_t *input,unsigned m,unsigned pos,unsigned bank)
{
    (void)ctx;(void)input;(void)m;(void)pos;(void)bank;
    return 0;
}

static uint64_t draft_kv_offset(const struct official *o,unsigned bank)
{
    return o->layout.region[G48_KV0+bank].addr-o->io->pool.address;
}

static int mirror_draft_tail(struct official *o)
{
    if(!o->history) return 0;
    const uint64_t tail=(o->history-1)*(uint64_t)KV_RECORD;
    return timed_pool_copy(o->io,draft_kv_offset(o,o->kv_bank)+tail,
                           draft_kv_offset(o,o->kv_bank^1u)+tail,KV_RECORD);
}

static int official_job(struct official *o,uint32_t token,uint32_t pos,unsigned tap,
                        struct g44_mail *mail,int head)
{
    struct g44_board job=*o->target;
    struct linux_io *io=o->io;
    struct g3_program *p=&o->companion[head?0:1];
    if(interrupted || token>=G3_VOCAB || !pos || pos>=job.max_ctx || o->history!=pos-1 || tap>=4)
        return -1;
    const unsigned tap_block=TAP_BLOCK+tap*(io->hidden/16);
    volatile uint32_t *bond=io->bond.mem;
    if(stage_embedding(io,bond+16u*EMBED_BLOCK,token)) return -1;
    p->bytes[90]=(uint8_t)tap_block;
    p->bytes[91]=(uint8_t)(tap_block>>8);
    __sync_synchronize();
    for(unsigned i=0;i<3;i++) job.regions[G44_W4+i]=o->layout.region[G48_W4+i];
    if(o->native_kv){
        if(mirror_draft_tail(o)) goto fail;
        g48_map_target(&o->pfx,&job);
    }else job.bank=0;
    job.regions[G44_KV0+job.bank]=o->layout.region[G48_KV0+o->kv_bank];
    job.regions[G44_KV0+(job.bank^1u)]=o->layout.region[G48_KV0+(o->kv_bank^1u)];
    job.position=pos;
    job.io.stage=official_staged;
    job.role=head?G49_DRAFT:G49_REPAIR;
    /* P6A KV-only ignores history DMA but validates K = CTX_LEN + 1.
     * P5-M2 repair keeps the C49 one-record short scan. */
    const uint32_t history=(head || o->native_kv)?pos-1:(uint32_t)(pos>1);
    const int rc=g44_companion(&job,p,token,head,history,mail);
    o->target->epoch=job.epoch;
    if(rc) goto fail;
    if(o->native_kv && !head){
        const uint64_t shadow=draft_kv_offset(o,o->kv_bank^1u);
        /* Hardware writes at absolute pos; the compact draft starts at
         * position 1. Move the drained row within shadow before publish. */
        if(timed_pool_copy(io,shadow+pos*(uint64_t)KV_RECORD,
                           shadow+(pos-1)*(uint64_t)KV_RECORD,KV_RECORD) ||
           g50_publish_kv(&job,mail)) goto fail;
        o->kv_bank^=1u;
        o->history++;
    }
    o->cycles+=mail->cycles;
    return 0;
fail:
    o->target->poisoned=1;
    return -1;
}

static int official_record(struct official *o,uint32_t pos)
{
    if(!pos || pos>=o->io->max_ctx || o->history!=pos-1) return -1;
    const uint64_t active=draft_kv_offset(o,o->kv_bank);
    const uint64_t shadow=draft_kv_offset(o,o->kv_bank^1u);
    /* Signed RTL uses the absolute RoPE position for the shadow write.
     * It reads active history as a compact zero-based array. */
    if(timed_pool_copy(o->io,shadow+pos*(uint64_t)KV_RECORD,
                active+(pos-1)*(uint64_t)KV_RECORD,KV_RECORD)) return -1;
    o->history++;
    return 0;
}

static int official_repair(struct official *o,uint32_t token,uint32_t pos,unsigned tap)
{
    struct g44_mail mail;
    const uint64_t before=monotonic_ns();
    const int rc=official_job(o,token,pos,tap,&mail,0) || (!o->native_kv && official_record(o,pos));
    o->repair_ns+=monotonic_ns()-before;
    return rc?-1:0;
}

static int official_prefill(struct official *o,const uint32_t *tokens,unsigned slots,uint32_t *next,
                            struct g44_mail *mail)
{
    const uint32_t start=o->target->position;
    if(interrupted || !tokens || !slots || slots>4 || !o->target_plans.by_m[slots]) return -1;
    if(start && official_repair(o,tokens[0],start,o->tap_slot)) goto fail;
    g48_map_target(&o->pfx,o->target);
    if(g44_prefill(o->target,o->target_plans.by_m[slots],tokens,next,mail)) goto fail;
    o->cycles+=mail->cycles;
    g48_legacy_published(&o->pfx);
    for(unsigned i=1;i<slots;i++)
        if(official_repair(o,tokens[i],start+i,i-1)) goto fail;
    o->tap_slot=slots-1;
    return 0;
fail:
    o->target->poisoned=1;
    return -1;
}

static int official_trial(void *ctx,uint32_t seed,uint32_t *guess)
{
    struct official *o=ctx;
    struct g44_mail mail;
    o->trial_pos=o->target->position;
    if(official_job(o,seed,o->trial_pos,o->tap_slot,&mail,1) || mail.slot[0].token>=SHORTLIST)
        return -1;
    *guess=o->ids[mail.slot[0].token];
    return 0;
}

static int official_commit(void *ctx,const uint32_t input[2],unsigned kept,const struct g44_mail *mail)
{
    struct official *o=ctx;
    o->cycles+=mail->cycles;
    if(official_record(o,o->trial_pos) ||
       (kept==2 && official_repair(o,input[1],o->trial_pos+1,0))) return -1;
    o->tap_slot=kept-1;
    return 0;
}

static int official_batch(struct official *o,uint32_t seed,uint32_t out[4],
                           unsigned *delivered,struct g44_mail *mail)
{
    if(o->target->position==0 || o->target->max_ctx-o->target->position<2){
        *delivered=1;
        return official_prefill(o,&seed,1,out,mail);
    }
    uint32_t input[2]={seed,0};
    const uint32_t start=o->target->position;
    unsigned kept=0;
    *delivered=0;
    if(official_trial(o,seed,&input[1])) goto fail;
    if(input[1]==QWEN_EOS || input[1]==QWEN_IM_END){
        /* Never consume an EOS as a speculative second user-visible token.
         * The draft has already produced the canonical KV for slot zero. */
        g48_map_target(&o->pfx,o->target);
        if(g44_prefill(o->target,o->target_plans.by_m[1],input,out,mail)) goto fail;
        g48_legacy_published(&o->pfx);
        if(official_commit(o,input,1,mail)) goto fail;
        *delivered=1;
        return 0;
    }
    if(g48_verify(&o->pfx,o->target,o->target_plans.by_m[2],input,mail,&kept) ||
       o->target->position!=start+kept || official_commit(o,input,kept,mail)) goto fail;
    for(unsigned i=0;i<kept;i++) out[i]=mail->slot[i].token;
    *delivered=kept;
    return 0;
fail:
    o->target->poisoned=1;
    return -1;
}

static int official_decode(struct official *o,uint32_t seed,uint32_t out[4],
                           unsigned *delivered,struct g44_mail *mail)
{
    const uint32_t pos=o->target->position;
    const int can_pair=pos && o->target->max_ctx-pos>=2;
    const int spec=can_pair && mtp_choose(&o->control,o->io->hidden,pos);
    const uint64_t start=monotonic_ns(),repair_start=o->repair_ns;
    o->last_spec=spec;
    int rc;
    if(spec){
        rc=official_batch(o,seed,out,delivered,mail);
    }else{
        *delivered=1;
        rc=official_prefill(o,&seed,1,out,mail);
    }
    uint64_t elapsed=monotonic_ns()-start;
    /* Compare with M=1 target plus its normal host costs. Continued draft
     * cache warming is an adaptive-mode cost, not part of pure M=1. */
    if(!spec && o->repair_ns-repair_start<elapsed) elapsed-=o->repair_ns-repair_start;
    if(!rc && can_pair)
        mtp_observe(&o->control,o->io->hidden,pos,spec,*delivered,elapsed/1e6);
    return rc;
}
