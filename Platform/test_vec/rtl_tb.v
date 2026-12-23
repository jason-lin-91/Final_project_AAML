`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, v=0; reg [6:0] f; reg [31:0] a,b;
  wire done; wire [31:0] out;
  always #5 clk=~clk;
  npu_vec dut(.clk(clk),.rst_n(rst_n),.cmd_valid(v),.cmd_funct7(f),.cmd_rs1(a),.cmd_rs2(b),.cmd_done(done),.cmd_out(out));
  integer fd,r,n=0,err=0,w,maxw=0; reg [31:0] ff,aa,bb,ee;
  initial begin
    fd=$fopen("vec.txt","r");
    repeat(4) @(negedge clk); rst_n=1; @(negedge clk);
    while($fscanf(fd,"%h %h %h %h\n",ff,aa,bb,ee)==4) begin
      v=1; f=ff; a=aa; b=bb; @(negedge clk); v=0; w=1;
      while(!done && w<100) begin @(negedge clk); w=w+1; end
      if(w>maxw) maxw=w;
      if(!done || out!==ee) begin err=err+1; if(err<10) $display("MISMATCH #%0d f=%h a=%h b=%h exp=%h got=%h done=%b",n,ff,aa,bb,ee,out,done); end
      n=n+1; @(negedge clk);
    end
    $display("RTL vs C model: %0d commands, %0d mismatches, max latency %0d cycles",n,err,maxw);
    $finish;
  end
endmodule
