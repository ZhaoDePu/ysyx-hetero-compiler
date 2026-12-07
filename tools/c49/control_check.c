/* Use the shipping allocator and copier with private RAM at host-test speed. */
#define _GNU_SOURCE
#define main unused_board_entry
#include "../../runtime/gen3_v32/linux.c"
#undef main

#include <assert.h>

static void check_controller(void)
{
    struct mtp_control c={0};
    enum mtp_policy mode;
    assert(!mtp_policy_parse("always",&mode) && mode==MTP_ALWAYS);
    assert(!mtp_policy_parse("off",&mode) && mode==MTP_OFF);
    assert(mtp_policy_parse("dynamic",&mode));
    assert(!mtp_choose(&c,1024,20));
    mtp_observe(&c,1024,20,0,1,43.68);
    for(unsigned pos=21;pos<24;pos++){
        assert(mtp_choose(&c,1024,pos));
        mtp_observe(&c,1024,pos,1,1,65);
    }
    assert(!mtp_choose(&c,1024,24));
    mtp_observe(&c,1024,24,0,1,44.176);
    assert(!mtp_choose(&c,1024,54));
    assert(mtp_choose(&c,1024,55) && c.probing);
    mtp_observe(&c,1024,55,1,2,65);
    assert(!mtp_choose(&c,1024,57));
    mtp_observe(&c,1024,57,0,1,48.268);
    assert(mtp_choose(&c,1024,67) && c.probing);
    mtp_observe(&c,1024,67,1,2,65);
    assert(mtp_choose(&c,1024,69) && !c.probing);
    assert(c.switches==5);
    c=(struct mtp_control){0};
    mtp_observe(&c,2048,1700,0,1,296.1);
    assert(!mtp_choose(&c,2048,1701) && !mtp_choose(&c,2048,1764));
    assert(mtp_choose(&c,2048,1765) && c.probing);
    c.policy=MTP_ALWAYS;
    assert(mtp_choose(&c,2048,2046));
    c.policy=MTP_OFF;
    assert(!mtp_choose(&c,2048,2046));
    puts("PASS M2 -> M1 -> M2 controller, low-tau stop, hysteresis and deep-context probe");
}

static void check_timing(void)
{
    struct linux_io io={0};
    struct g44_mail m={.cycles=600000000};
    uint32_t before[24]={0};
    before[20]=UINT32_C(4100000000);
    m.counters[5][0]=before[20]+UINT32_C(600000000);
    m.counters[0][3]=31;
    for(unsigned i=0;i<10;i++) g49_account(&io.ledger,before,&m,(enum g49_role)(i%3));
    assert(io.ledger.counters[5][0]==UINT64_C(6000000000));
    assert(io.ledger.counters[0][3]==31 && io.ledger.jobs==10);
    assert(g49_timeout(0,0,1)==300000000 && g49_timeout(0,2047,1)==463760000);
    assert(g49_timeout(0,2046,2)==627360000 && g49_timeout(50000000,2047,4)==50000000);
    assert(!report_json(stdout,&io,1,2,2047,166.665));
}

static void check_mirror(void)
{
    const size_t bank_bytes=6u*2048*KV_RECORD;
    const size_t plane=2048*KV_RECORD;
    const size_t full=1138*KV_RECORD;
    uint8_t *mem=mmap(NULL,2*bank_bytes,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
    assert(mem!=MAP_FAILED);
    struct linux_io b={.pool={.mem=mem,.size=2*bank_bytes},.max_ctx=2048};
    b.offset[G44_KV1]=bank_bytes;
    memset(mem,0x18,bank_bytes);
    memset(mem+bank_bytes,0x18,bank_bytes);
    b.kv_valid[0]=b.kv_valid[1]=1136;
    /* Commit two; the opposite bank has two old records and one rejected suffix. */
    for(unsigned l=0;l<6;l++){
        memset(mem+l*plane+1136*KV_RECORD,0x25,2*KV_RECORD);
        memset(mem+bank_bytes+l*plane+1138*KV_RECORD,0x99,KV_RECORD);
    }
    assert(!target_mirror(&b,0,1138));
    assert(b.target_copy_bytes==13056);
    for(unsigned l=0;l<6;l++){
        assert(!memcmp(mem+l*plane,mem+bank_bytes+l*plane,full));
        assert(mem[bank_bytes+l*plane+full]==0x99);
    }
    /* M1, M2 p1, M4 prefill, then a same-position retry. */
    const unsigned commits[]={1,1,4,0};
    uint32_t pos=1138;
    for(unsigned i=0;i<4;i++){
        const unsigned active=(i+1)%2;
        const unsigned k=commits[i];
        const uint64_t copied=b.target_copy_bytes;
        for(unsigned l=0;l<6;l++) memset(mem+active*bank_bytes+l*plane+pos*KV_RECORD,0x46+i,k*KV_RECORD);
        pos+=k;
        assert(!target_mirror(&b,active,pos) && b.target_copy_bytes-copied==6u*k*KV_RECORD);
        for(unsigned l=0;l<6;l++)
            assert(!memcmp(mem+l*plane,mem+bank_bytes+l*plane,pos*KV_RECORD));
    }
    assert(target_mirror(&b,0,pos-1) && target_mirror(&b,0,pos+5));
    uint64_t start=monotonic_ns();
    for(unsigned n=0;n<200;n++) for(unsigned l=0;l<6;l++)
        assert(!pool_copy(&b,l*plane,bank_bytes+l*plane,full));
    const uint64_t old_ns=monotonic_ns()-start;
    start=monotonic_ns();
    for(unsigned n=0;n<200;n++){
        b.kv_valid[0]=b.kv_valid[1]=1136;
        assert(!target_mirror(&b,0,1138));
    }
    printf("PASS target KV tail x86 mapped RAM, full_bytes=%zu tail_bytes=13056 full_us=%.3f tail_us=%.3f\n",
           6*full,old_ns/200000.0,(monotonic_ns()-start)/200000.0);
    assert(!munmap(mem,2*bank_bytes));
}

int main(void)
{
    check_controller();
    check_timing();
    check_mirror();
    return 0;
}
