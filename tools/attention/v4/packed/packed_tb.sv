`timescale 1ns / 1ps
// NPU CPU interface. No memory operation is expected in this test.
module packed_tb;
  reg clk=0, rst_n=0, start=0;
  reg [3:0] f3;
  reg [31:0] f7, lhs, rhs;
  wire [31:0] result;
  wire done, cmo, arvalid, awvalid, wvalid;
  always #5 clk=~clk;

  NPU dut (
    .clk(clk), .rst_n(rst_n), .rs1_i(lhs), .rs2_i(rhs),
    .NPU_start(start), .funct3_i(f3), .funct7_i(f7),
    .NPU_done(done), .NPU_out(result),
    .npu_cmo_req(cmo), .npu_cmo_done(1'b0),
    .M_AXI_AWVALID(awvalid), .M_AXI_WVALID(wvalid), .M_AXI_ARVALID(arvalid),
    .M_AXI_AWREADY(1'b0), .M_AXI_WREADY(1'b0), .M_AXI_ARREADY(1'b0),
    .M_AXI_BVALID(1'b0), .M_AXI_BRESP(2'b00), .M_AXI_RID(4'd0),
    .M_AXI_RDATA(32'd0), .M_AXI_RRESP(2'b00), .M_AXI_RLAST(1'b0),
    .M_AXI_RVALID(1'b0));
  always @(negedge clk)
    if (rst_n && {cmo,arvalid,awvalid,wvalid} !== 4'd0)
      $fatal(1,"unexpected CMO or DMA request");

  integer line=0;
  // NPU_start pulses for one cycle. Poison inputs thereafter to verify latching.
  // Response latency counts rising edges following the accept edge (edge 0).
  task automatic send(input [3:0] kind, input [31:0] op, a, b, expected);
    integer latency, i;
    begin
      latency=(kind==5 && op>=8 && op<=11) ? 11 :
              (kind==5 || kind==6 || kind==0) ? 1 : 0;
      @(negedge clk);
      if (done!==0) $fatal(1,"done remained asserted at vector %0d",line);
      start=1; f3=kind; f7=op; lhs=a; rhs=b;
      for (i=0;i<=latency;i=i+1) begin
        @(negedge clk);
        start=0; f3='x; f7='x; lhs='x; rhs='x;
        if (done !== (i==latency))
          $fatal(1,"done=%b vector=%0d f3=%0d op=%h cycle=%0d expected latency=%0d",
                 done,line,kind,op,i,latency);
      end
      if (result!==expected)
        $fatal(1,"vector=%0d f3=%0d op=%h lhs=%h rhs=%h got=%h expected=%h",
               line,kind,op,a,b,result,expected);
    end
  endtask

  task automatic reset;
    begin
      start=0; rst_n=0;
      repeat (3) @(negedge clk);
      if (done!==0 || result!==0) $fatal(1,"unclean reset");
      rst_n=1;
      repeat (13) begin
        @(negedge clk);
        if (done!==0) $fatal(1,"stale completion after reset");
      end
    end
  endtask

  task automatic controls;
    begin
      send(6,'h1e,0,0,262144);
      send(6,'h1f,0,0,32'h4e505531);
      send(6,'h11,0,0,0); // GEMM status
      send(0,3,32'hfffffffe,4,5);
      send(5,0,0,0,32'h4e340001);
      send(5,7'h7f,0,0,32'hffffffff);
      send(7,0,1,2,0);
    end
  endtask

  // Positive shift, multiplier 1/2: identity before clamp. Test all table
  // addresses by loading signed x+y, x-y, y-x, plus centered multiplication.
  task automatic configure_and_test;
    integer mode, v;
    begin
      for (mode=0;mode<4;mode=mode+1) begin
        send(5,1,mode,32'h40000000,0);
        send(5,2,1,0,0);
        if (mode!=1)
          for (v=-128;v<128;v=v+1)
            send(5,3,(mode==3)? -v : v,(mode==2)? -v : v,0);
      end
      send(5,8, 32'h7fff0080,32'h820281ff,32'h01018180);
      send(5,9, 32'h7fff0080,32'h820281ff,32'h80fe007f);
      send(5,10,32'h7fff0080,32'h820281ff,32'h7ffd7f81);
      send(5,11,32'h7fff0080,32'h820281ff,32'h8003817f);
    end
  endtask

  integer fd, got, rows, packed_ops=0;
  reg [31:0] op, a, b, refvalue;
  initial begin
    reset();
    controls();
    configure_and_test();
    // Cancel a partly completed arithmetic instruction and reload all modes.
    @(negedge clk);
    start=1; f3=5; f7=9; lhs=32'h20202020; rhs=32'h10101010;
    @(negedge clk);
    start=0;
    repeat (7) @(negedge clk);
    reset();
    controls();
    configure_and_test();
    $display("PASS control routes, 256 KiB CAP, NPU ID, scalar, unknown op, reset/reload and four signed modes");
    if ($value$plusargs("rows=%d",rows)) begin
      reset();
      fd=$fopen("vectors.txt","r");
      if (fd==0) $fatal(1,"missing vectors.txt");
      for (line=1;line<=rows;line=line+1) begin
        got=$fscanf(fd,"%h %h %h %h",op,a,b,refvalue);
        if (got!=4) $fatal(1,"invalid vector %0d",line);
        send(5,op,a,b,refvalue);
        if (op>=8 && op<=11) packed_ops=packed_ops+1;
      end
      got=$fscanf(fd,"%h",op);
      if (!$feof(fd) || got>0 || packed_ops==0)
        $fatal(1,"extra fields or empty arithmetic test");
      $fclose(fd);
      $display("PASS vectors=%0d packed_ops=%0d packed_output_bytes=%0d",rows,packed_ops,packed_ops*4);
    end
    controls();
    @(negedge clk);
    if (done!==0) $fatal(1,"done did not clear");
    $display("PASS top done pulse, packed latency 11 cycles after acceptance, no extra CMO/AXI requests");
    $finish(0);
  end
endmodule
