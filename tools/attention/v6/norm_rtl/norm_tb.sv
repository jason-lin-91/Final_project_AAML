`timescale 1ns / 1ps
// Replay funct3=5 commands through the CPU interface, one outstanding at a time.
module norm_tb;
    reg clk=0, rst_n=0, start=0;
    reg [31:0] op, lhs, rhs, expected;
    wire [31:0] result;
    wire done, cmo, ar, aw, w;
    always #5 clk = !clk;
    NPU dut (
        .clk(clk), .rst_n(rst_n), .rs1_i(lhs), .rs2_i(rhs),
        .NPU_start(start), .funct3_i(4'd5), .funct7_i(op),
        .NPU_done(done), .NPU_out(result),
        .npu_cmo_req(cmo), .npu_cmo_done(1'b0),
        .M_AXI_AWVALID(aw), .M_AXI_WVALID(w), .M_AXI_ARVALID(ar),
        .M_AXI_AWREADY(1'b0), .M_AXI_WREADY(1'b0), .M_AXI_ARREADY(1'b0),
        .M_AXI_BVALID(1'b0), .M_AXI_BRESP(2'b00), .M_AXI_RID(4'd0),
        .M_AXI_RDATA(32'd0), .M_AXI_RRESP(2'b00), .M_AXI_RLAST(1'b0),
        .M_AXI_RVALID(1'b0));
    always @(negedge clk)
        if (rst_n && {ar,aw,w,cmo} !== 4'd0) $fatal(1, "unexpected memory command");

    integer fd, count, i, j, latency, scans=0, captures=0;
    initial begin
        repeat (3) @(negedge clk);
        rst_n=1;
        fd=$fopen("vectors.txt","r");
        if (!fd || !$value$plusargs("count=%d",count)) $fatal(1,"missing vectors/count");
        for (i=1; i<=count; i=i+1) begin
            @(negedge clk);
            if (done!==0) $fatal(1,"stale completion before %0d",i);
            if ($fscanf(fd,"%h %h %h %h",op,lhs,rhs,expected)!=4)
                $fatal(1,"bad vector %0d",i);
            if (op==14) scans=scans+1;
            if (op==12) captures=captures+1;
            latency=(op==14) ? 516 : (op>=8 && op<=12) ? 11 : 1;
            start=1;
            // The acceptance edge is cycle 0. Poison all operands afterwards.
            for (j=0; j<=latency; j=j+1) begin
                @(negedge clk);
                start=0; lhs='x; rhs='x; op='x;
                if (done!==(j==latency))
                    $fatal(1,"vector %0d done=%b at cycle %0d expected %0d",i,done,j,latency);
            end
            if (result!==expected)
                $fatal(1,"vector %0d got %h expected %h",i,result,expected);
        end
        $fclose(fd);
        if (!scans || !captures) $fatal(1,"missing V6 commands");
        // Reset while draining the final scan. The canceled result must not escape.
        @(negedge clk); start=1; op=14; lhs=0; rhs=0;
        @(negedge clk); start=0;
        repeat (512) @(negedge clk);
        rst_n=0;
        repeat (3) @(negedge clk);
        rst_n=1;
        repeat (10) begin
            @(negedge clk);
            if (done!==0 || result!==0) $fatal(1,"stale completion after reset");
        end
        $display("PASS NPU norm stats commands=%0d captures=%0d scans=%0d op12=11 op14=516 cycles after acceptance",count,captures,scans);
        $finish;
    end
endmodule
