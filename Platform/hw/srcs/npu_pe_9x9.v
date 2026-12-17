`timescale 1ns / 1ps
// ============================================================================
// npu_pe_9x9.v
// Output-stationary 9b x 9b signed MAC processing element with int32 accumulator
// ============================================================================
(* use_dsp = "yes" *)
module npu_pe_9x9 (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear,
    input  wire               en,
    input  wire signed [8:0]  a_in,
    input  wire signed [8:0]  b_in,
    output reg  signed [8:0]  a_out,
    output reg  signed [8:0]  b_out,
    output reg  signed [31:0] acc_out
);
    wire signed [17:0] prod = a_in * b_in;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_out   <= 9'sd0;
            b_out   <= 9'sd0;
            acc_out <= 32'sd0;
        end else if (clear) begin
            a_out   <= 9'sd0;
            b_out   <= 9'sd0;
            acc_out <= 32'sd0;
        end else if (en) begin
            a_out   <= a_in;
            b_out   <= b_in;
            acc_out <= acc_out + {{14{prod[17]}}, prod};
        end
    end
endmodule
