module tb_image;
    reg clk=0,rst=1;
    always #1 clk=~clk;
    reg host_valid=0;
    wire host_ready;
    reg [11:0] host_word=0;
    reg [31:0] host_data=0;
    reg [3:0] host_strb=4'hf;
    reg npc_req=0;
    reg [11:0] npc_word=0;
    wire npc_ready,npc_valid;
    wire [31:0] npc_data;
    reg start=0,cancel=0;
    wire start_ready,busy,irq,barrier,abort;
    wire [3:0] fault,barrier_prefix;
    wire [15:0] epoch,slot_busy;
    wire [63:0] slot_gen;
    wire [255:0] tile_progress,descriptor;
    wire [511:0] header;
    wire macro_valid;
    wire macro_ready=1;
    wire [3:0] macro_mask,macro_slot,macro_gen;
    wire [127:0] macro_mat0,macro_mat1;
    reg complete=0,complete_error=0;
    reg [15:0] complete_epoch=0;
    reg [3:0] complete_slot=0,complete_gen=0;
    reg progress_valid=0;
    reg [15:0] progress_epoch=0;
    reg [3:0] progress_slot=0,progress_gen=0;
    reg [15:0] progress_tiles=0;
    reg engine_idle=1,stores_idle=1;
    z15_gen3_macro_dispatch #(.CAPABILITIES(12'hfff)) dut(.*);

    reg [31:0] mem[0:4095];
    integer count, word_count, matrix_word, at, accepted=0;
    integer cycle=0, launched=0, store_count=-1, last_b=0;
    integer age=-1;
    string path;
    reg [255:0] wanted;
    reg [127:0] tensor0,tensor1;
    reg [3:0] expected_mask;
    initial begin
        if (!$value$plusargs("image=%s",path) || !$value$plusargs("words=%d",word_count))
            $fatal(1,"specify +image and +words");
        $readmemh(path,mem,0,word_count-1);
        count=int'(mem[2]); matrix_word=int'(mem[5]>>2);
        expected_mask=mem[9][3:0];
        repeat(4) @(negedge clk);
        rst=0;
        for(integer i=0;i<word_count;i=i+1) begin
            host_valid=1; host_word=12'(i); host_data=mem[i];
            @(negedge clk);
        end
        host_valid=0;
        @(negedge clk);
        if(!start_ready) $fatal(1,"start not ready");
        start=1; launched=cycle;
        @(negedge clk);
        start=0; stores_idle=0;
        wait(irq);
        if(fault!=0 || !barrier || accepted!=count-1 || !stores_idle ||
           barrier_prefix!==mem[16+8*(count-1)+1][31:28] || cycle<last_b)
            $fatal(1,"barrier/last B failure fault=%d count=%d",fault,accepted);
        $display("ABI31 PASS words=%0d desc=%0d dispatch_cycles=%0d last_B=%0d mask=%0x prefix=%0d",
                 word_count,count,cycle-launched,last_b-launched,expected_mask,barrier_prefix);
        $finish;
    end
    always @(posedge clk) begin
        cycle <= cycle+1;
        if(cycle>50000) $fatal(1,"dispatch timeout");
        if(macro_valid && macro_ready) begin
            at=16+8*accepted;
            for(integer j=0;j<8;j=j+1) wanted[32*j+:32]=mem[at+j];
            if(wanted!==descriptor || macro_mask!==expected_mask)
                $fatal(1,"wire mismatch at %0d expected %h got %h",accepted,wanted,descriptor);
            if(age>=0 || slot_busy[macro_slot])
                $fatal(1,"live slot reused");
            if(mem[at+4]!=32'hffffffff) begin
                for(integer j=0;j<4;j=j+1) tensor0[32*j+:32]=mem[matrix_word+4*mem[at+4]+j];
                if(macro_mat0!==tensor0) $fatal(1,"first tensor at %0d",accepted);
                if(mem[at][15:0]==16'h0101) begin
                    for(integer j=0;j<4;j=j+1) tensor1[32*j+:32]=mem[matrix_word+4*mem[at+5]+j];
                    if(macro_mat1!==tensor1) $fatal(1,"second tensor at %0d",accepted);
                end
            end
            accepted <= accepted+1;
            age <= 4+(accepted%3);
            complete_epoch <= epoch;
            complete_slot <= macro_slot;
            complete_gen <= macro_gen;
            engine_idle <= 0;
        end
        if(age>0) age <= age-1;
        if(age==0) begin
            complete <= 1; age <= -1;
            engine_idle <= 1;
            if(accepted==count-1) store_count <= 13;
        end
        if(complete) complete <= 0;
        if(store_count>0) store_count <= store_count-1;
        if(store_count==0) begin
            store_count <= -1; stores_idle <= 1; last_b <= cycle;
        end
    end
endmodule
