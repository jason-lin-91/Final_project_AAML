`timescale 1ns / 1ps
// ============================================================================
// npu_sa_8x8.v
// 8x8 Output-Stationary Systolic Array with input skew registers
//   - Feeds 8 signed 9-bit A elements and 8 signed 9-bit B elements per cycle
//   - Row r of A is skewed by r cycles; Col c of B is skewed by c cycles
//   - Total active cycles for inner dimension K: K + 14 (0 .. K+13)
//   - Random-access read port (rd_r, rd_c) -> rd_acc (registered, 1 cycle)
// ============================================================================
module npu_sa_8x8 (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear,
    input  wire               en,
    input  wire [8*9-1:0]     a_flat,
    input  wire [8*9-1:0]     b_flat,
    input  wire [2:0]         rd_r,
    input  wire [2:0]         rd_c,
    output reg  signed [31:0] rd_acc
);
    // Unpack flat vectors
    wire signed [8:0] a_vec [0:7];
    wire signed [8:0] b_vec [0:7];

    genvar gi;
    generate
        for (gi = 0; gi < 8; gi = gi + 1) begin : g_unpack
            assign a_vec[gi] = a_flat[gi*9 +: 9];
            assign b_vec[gi] = b_flat[gi*9 +: 9];
        end
    endgenerate

    // Input skew shift registers: row r delayed by r cycles, col c delayed by c cycles
    wire signed [8:0] a_skewed [0:7];
    wire signed [8:0] b_skewed [0:7];

    assign a_skewed[0] = a_vec[0];
    assign b_skewed[0] = b_vec[0];

    generate
        for (gi = 1; gi < 8; gi = gi + 1) begin : g_skew
            reg signed [8:0] a_sr [0:gi-1];
            reg signed [8:0] b_sr [0:gi-1];
            integer s;
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    for (s = 0; s < gi; s = s + 1) begin
                        a_sr[s] <= 9'sd0;
                        b_sr[s] <= 9'sd0;
                    end
                end else if (clear) begin
                    for (s = 0; s < gi; s = s + 1) begin
                        a_sr[s] <= 9'sd0;
                        b_sr[s] <= 9'sd0;
                    end
                end else if (en) begin
                    a_sr[0] <= a_vec[gi];
                    b_sr[0] <= b_vec[gi];
                    for (s = 1; s < gi; s = s + 1) begin
                        a_sr[s] <= a_sr[s-1];
                        b_sr[s] <= b_sr[s-1];
                    end
                end
            end
            assign a_skewed[gi] = a_sr[gi-1];
            assign b_skewed[gi] = b_sr[gi-1];
        end
    endgenerate

    // 8x8 PE mesh interconnects
    wire signed [8:0]  a_mesh [0:7][0:8];
    wire signed [8:0]  b_mesh [0:8][0:7];
    wire signed [31:0] acc_mesh [0:7][0:7];

    genvar r, c;
    generate
        for (r = 0; r < 8; r = r + 1) begin : g_row
            assign a_mesh[r][0] = a_skewed[r];
            for (c = 0; c < 8; c = c + 1) begin : g_col
                if (r == 0) begin : g_top
                    assign b_mesh[0][c] = b_skewed[c];
                end
                npu_pe_9x9 u_pe (
                    .clk    (clk),
                    .rst_n  (rst_n),
                    .clear  (clear),
                    .en     (en),
                    .a_in   (a_mesh[r][c]),
                    .b_in   (b_mesh[r][c]),
                    .a_out  (a_mesh[r][c+1]),
                    .b_out  (b_mesh[r+1][c]),
                    .acc_out(acc_mesh[r][c])
                );
            end
        end
    endgenerate

    // Registered readout mux (keeps 64:1 mux off requant critical path)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_acc <= 32'sd0;
        end else begin
            rd_acc <= acc_mesh[rd_r][rd_c];
        end
    end
endmodule
