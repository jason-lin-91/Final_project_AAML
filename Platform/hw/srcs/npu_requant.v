`timescale 1ns / 1ps
// ============================================================================
// npu_requant.v
// Bit-exact TFLM / gemmlowp double-rounding per-tensor requantization pipeline
// (matches MultiplyByQuantizedMultiplier without TFLITE_SINGLE_ROUNDING)
//
// Latency: 4 clock cycles, throughput: 1 element / cycle.
// ============================================================================
module npu_requant (
    input  wire               clk,
    input  wire               rst_n,

    input  wire               in_valid,
    input  wire signed [31:0] in_acc,
    input  wire signed [31:0] in_mul,
    input  wire signed [31:0] in_shift,
    input  wire signed [31:0] in_out_off,
    input  wire signed [15:0] in_act_min,
    input  wire signed [15:0] in_act_max,

    output reg                out_valid,
    output reg  signed [7:0]  out_q
);

    // ------------------------------------------------------------------------
    // Stage 1: Split shift into left_shift / right_shift and apply left shift
    // ------------------------------------------------------------------------
    wire        shift_pos  = (in_shift > 32'sd0);
    wire [4:0]  left_sh    = shift_pos ? in_shift[4:0] : 5'd0;
    wire [31:0] neg_shift  = -in_shift;
    wire [4:0]  right_sh   = shift_pos ? 5'd0 : neg_shift[4:0];
    wire signed [31:0] x_s0 = in_acc <<< left_sh;

    reg                v1;
    reg  signed [31:0] x_r1;
    reg  signed [31:0] mul_r1;
    reg  [4:0]         rsh_r1;
    reg                ovf_r1;
    reg  signed [31:0] off_r1;
    reg  signed [15:0] min_r1;
    reg  signed [15:0] max_r1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1     <= 1'b0;
            x_r1   <= 32'sd0;
            mul_r1 <= 32'sd0;
            rsh_r1 <= 5'd0;
            ovf_r1 <= 1'b0;
            off_r1 <= 32'sd0;
            min_r1 <= -16'sd128;
            max_r1 <= 16'sd127;
        end else begin
            v1     <= in_valid;
            x_r1   <= x_s0;
            mul_r1 <= in_mul;
            rsh_r1 <= right_sh;
            ovf_r1 <= (x_s0 == 32'sh8000_0000) && (in_mul == 32'sh8000_0000);
            off_r1 <= in_out_off;
            min_r1 <= in_act_min;
            max_r1 <= in_act_max;
        end
    end

    // ------------------------------------------------------------------------
    // Stage 2: 32x32 signed multiply -> 64-bit product (DSP48 cascade)
    // ------------------------------------------------------------------------
    reg                v2;
    reg  signed [63:0] ab_r2;
    reg  [4:0]         rsh_r2;
    reg                ovf_r2;
    reg  signed [31:0] off_r2;
    reg  signed [15:0] min_r2;
    reg  signed [15:0] max_r2;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v2     <= 1'b0;
            ab_r2  <= 64'sd0;
            rsh_r2 <= 5'd0;
            ovf_r2 <= 1'b0;
            off_r2 <= 32'sd0;
            min_r2 <= -16'sd128;
            max_r2 <= 16'sd127;
        end else begin
            v2     <= v1;
            ab_r2  <= x_r1 * mul_r1;
            rsh_r2 <= rsh_r1;
            ovf_r2 <= ovf_r1;
            off_r2 <= off_r1;
            min_r2 <= min_r1;
            max_r2 <= max_r1;
        end
    end

    // ------------------------------------------------------------------------
    // Stage 3: SaturatingRoundingDoublingHighMul
    //   ab >= 0: (ab + 2^30) / 2^31 (trunc)          = (ab + 2^30) >>> 31
    //   ab <  0: (ab + (1-2^30) + (2^31-1)) >>> 31   = (ab + 2^30) >>> 31
    // ------------------------------------------------------------------------
    wire signed [63:0] ab_nudged_s2 = ab_r2 + 64'sh0000_0000_4000_0000;
    wire signed [31:0] y_s2         = ovf_r2 ? 32'sh7FFF_FFFF : ab_nudged_s2[62:31];

    reg                v3;
    reg  signed [31:0] y_r3;
    reg  [4:0]         rsh_r3;
    reg  signed [31:0] off_r3;
    reg  signed [15:0] min_r3;
    reg  signed [15:0] max_r3;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v3     <= 1'b0;
            y_r3   <= 32'sd0;
            rsh_r3 <= 5'd0;
            off_r3 <= 32'sd0;
            min_r3 <= -16'sd128;
            max_r3 <= 16'sd127;
        end else begin
            v3     <= v2;
            y_r3   <= y_s2;
            rsh_r3 <= rsh_r2;
            off_r3 <= off_r2;
            min_r3 <= min_r2;
            max_r3 <= max_r2;
        end
    end

    // ------------------------------------------------------------------------
    // Stage 4: RoundingDivideByPOT + out_off + clamp to [act_min, act_max]
    // ------------------------------------------------------------------------
    wire [31:0]        mask_s3      = (32'd1 << rsh_r3) - 32'd1;
    wire [31:0]        rem_s3       = y_r3 & mask_s3;
    wire [31:0]        thresh_s3    = (mask_s3 >> 1) + {31'd0, y_r3[31]};
    wire               round_up_s3  = (rem_s3 > thresh_s3);
    wire signed [31:0] y_shifted_s3 = (y_r3 >>> rsh_r3) + (round_up_s3 ? 32'sd1 : 32'sd0);
    wire signed [32:0] z_off_s3     = {y_shifted_s3[31], y_shifted_s3} + {off_r3[31], off_r3};
    wire signed [32:0] min_ext_s3   = {{17{min_r3[15]}}, min_r3};
    wire signed [32:0] max_ext_s3   = {{17{max_r3[15]}}, max_r3};

    wire signed [32:0] z_clamped_s3 = (z_off_s3 < min_ext_s3) ? min_ext_s3 :
                                      (z_off_s3 > max_ext_s3) ? max_ext_s3 : z_off_s3;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            out_q     <= 8'sd0;
        end else begin
            out_valid <= v3;
            out_q     <= z_clamped_s3[7:0];
        end
    end

endmodule
