`timescale 1ns / 1ps
// ============================================================================
// npu_vec.v - 4-lane int8 vector unit for the Non-GEMM ops (CFU funct3 = 7)
//
// One custom instruction processes 4 packed int8 elements. Elementwise path:
//   index -> LUT_A / LUT_B -> add | sub | mul | squared-diff | pass
//         -> npu_requant (same bit-exact gemmlowp requant as the GEMM engine)
// The software C model of every command is in sw/app/vec_isa.h.
//
// funct7:
//   00 ID            01 SET_QMUL(mul, shift)   02 SET_QOUT(off, {max,min})
//   03 SET_LUT_A     04 SET_LUT_B (rs1 = index, rs2 = value)
//   05 SET_MODE      06 SET_MAX(value)         07 ACC_CLR      08 ACC_GET
//   10 EW4(a, b)     11 MAX4(x)                12 SMSUM4(x)    13 SMOUT4(x)
//   14 SUM4(x)       20 TR_PUT0(w0, w1)        21 TR_PUT1(w2, w3)
//   22 TR_GET(col)
// ============================================================================
module npu_vec (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        cmd_valid,
    input  wire [ 6:0] cmd_funct7,
    input  wire [31:0] cmd_rs1,
    input  wire [31:0] cmd_rs2,
    output reg         cmd_done,
    output reg  [31:0] cmd_out
);
    localparam [31:0] VEC_ID = 32'h5645_4331;  // "VEC1"

    localparam [2:0] M_ADD = 3'd0, M_SUB = 3'd1, M_MUL = 3'd2, M_SQD = 3'd3;

    // ---- configuration registers -------------------------------------------
    reg signed [31:0] q_mul, q_shift, q_off;
    reg signed [15:0] q_min, q_max;
    reg        [ 2:0] mode;
    reg signed [ 7:0] row_max;
    reg signed [31:0] acc;
    reg        [31:0] tr0, tr1, tr2, tr3;

    // ---- LUTs (distributed RAM) --------------------------------------------
    (* ram_style = "distributed" *) reg [31:0] lut_a[0:255];
    (* ram_style = "distributed" *) reg [31:0] lut_b[0:255];
    wire lut_a_we = cmd_valid && (cmd_funct7 == 7'h03);
    wire lut_b_we = cmd_valid && (cmd_funct7 == 7'h04);

    // ---- multi-cycle engine -------------------------------------------------
    localparam [1:0] OP_EW = 2'd0, OP_SMSUM = 2'd1, OP_SMOUT = 2'd2;
    reg        busy;
    reg [ 1:0] op;
    reg [31:0] src_a, src_b;
    reg [ 2:0] issue;          // lanes issued so far (0..4)
    reg [ 2:0] retired;        // lanes finished so far

    wire       issuing = busy && !issue[2];
    wire [7:0] byte_a  = src_a >> {issue[1:0], 3'b000};
    wire [7:0] byte_b  = src_b >> {issue[1:0], 3'b000};
    // Softmax index = row_max - x, always 0..255 because row_max >= x.
    wire [8:0] diff_w  = {row_max[7], row_max} - {byte_a[7], byte_a};
    wire [7:0] diff    = diff_w[7:0];

    // S0: table index registers
    reg       v0;
    reg [7:0] ia, ib;
    always @(posedge clk) begin
        ia <= (op == OP_EW) ? {~byte_a[7], byte_a[6:0]} : diff;
        ib <= (op == OP_EW) ? {~byte_b[7], byte_b[6:0]} : diff;
    end

    // S1: table read
    reg               v1;
    reg signed [31:0] va, vb;
    always @(posedge clk) begin
        if (lut_a_we) lut_a[cmd_rs1[7:0]] <= cmd_rs2;
        if (lut_b_we) lut_b[cmd_rs1[7:0]] <= cmd_rs2;
        va <= lut_a[ia];
        vb <= lut_b[ib];
    end

    // S2: add / subtract / pass
    reg               v2;
    reg signed [31:0] s2_sum;
    reg signed [17:0] s2_a, s2_b;
    always @(posedge clk) begin
        s2_sum <= (op == OP_SMOUT) ? vb :
                  (mode == M_ADD)  ? (va + vb) : (va - vb);
        s2_a   <= va[17:0];
        s2_b   <= vb[17:0];
    end

    // S3: 18x18 multiply (mul / squared difference)
    wire signed [17:0] mul_x = (mode == M_SQD) ? s2_sum[17:0] : s2_a;
    wire signed [17:0] mul_y = (mode == M_SQD) ? s2_sum[17:0] : s2_b;
    reg               v3;
    reg signed [35:0] s3_prod;
    reg signed [31:0] s3_sum;
    always @(posedge clk) begin
        s3_prod <= mul_x * mul_y;
        s3_sum  <= s2_sum;
    end

    // S4: select requant input
    wire use_prod = (op == OP_EW) && (mode == M_MUL || mode == M_SQD);
    reg               v4;
    reg signed [31:0] s4_x;
    always @(posedge clk) s4_x <= use_prod ? s3_prod[31:0] : s3_sum;

    wire              rq_valid;
    wire signed [7:0] rq_q;
    npu_requant u_requant (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (v4 && (op != OP_SMSUM)),
        .in_acc    (s4_x),
        .in_mul    (q_mul),
        .in_shift  (q_shift),
        .in_out_off(q_off),
        .in_act_min(q_min),
        .in_act_max(q_max),
        .out_valid (rq_valid),
        .out_q     (rq_q)
    );

    // MAX4 / SUM4 combinational helpers
    wire signed [7:0] x0 = cmd_rs1[7:0], x1 = cmd_rs1[15:8];
    wire signed [7:0] x2 = cmd_rs1[23:16], x3 = cmd_rs1[31:24];
    wire signed [7:0] m01 = (x0 > x1) ? x0 : x1;
    wire signed [7:0] m23 = (x2 > x3) ? x2 : x3;
    wire signed [7:0] m4  = (m01 > m23) ? m01 : m23;
    wire signed [9:0] sum4 = $signed({{2{x0[7]}}, x0}) + $signed({{2{x1[7]}}, x1})
                           + $signed({{2{x2[7]}}, x2}) + $signed({{2{x3[7]}}, x3});
    wire signed [31:0] acc_sum4 = acc + $signed({{22{sum4[9]}}, sum4});
    wire signed [7:0]  new_max  = (m4 > row_max) ? m4 : row_max;

    wire [4:0] col_sh = {cmd_rs1[1:0], 3'b000};
    wire [7:0] tr_b0 = tr0 >> col_sh, tr_b1 = tr1 >> col_sh;
    wire [7:0] tr_b2 = tr2 >> col_sh, tr_b3 = tr3 >> col_sh;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cmd_done <= 1'b0;
            cmd_out  <= 32'd0;
            busy     <= 1'b0;
            op       <= OP_EW;
            issue    <= 3'd0;
            retired  <= 3'd0;
            v0 <= 1'b0; v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0;
            src_a <= 32'd0; src_b <= 32'd0;
            q_mul <= 32'sd0; q_shift <= 32'sd0; q_off <= 32'sd0;
            q_min <= -16'sd128; q_max <= 16'sd127;
            mode    <= M_ADD;
            row_max <= -8'sd128;
            acc     <= 32'sd0;
            tr0 <= 32'd0; tr1 <= 32'd0; tr2 <= 32'd0; tr3 <= 32'd0;
        end else begin
            cmd_done <= 1'b0;
            v0 <= issuing;
            v1 <= v0;
            v2 <= v1;
            v3 <= v2;
            v4 <= v3;
            if (issuing) issue <= issue + 3'd1;

            if (cmd_valid) begin
                cmd_done <= 1'b1;
                cmd_out  <= 32'd0;
                case (cmd_funct7)
                    7'h00: cmd_out <= VEC_ID;
                    7'h01: begin q_mul <= cmd_rs1; q_shift <= cmd_rs2; end
                    7'h02: begin
                        q_off <= cmd_rs1;
                        q_min <= cmd_rs2[15:0];
                        q_max <= cmd_rs2[31:16];
                    end
                    7'h03, 7'h04: ;                    // LUT write (above)
                    7'h05: mode    <= cmd_rs1[2:0];
                    7'h06: row_max <= cmd_rs1[7:0];
                    7'h07: acc     <= 32'sd0;
                    7'h08: cmd_out <= acc;
                    7'h11: begin
                        row_max <= new_max;
                        cmd_out <= {{24{new_max[7]}}, new_max};
                    end
                    7'h14: begin acc <= acc_sum4; cmd_out <= acc_sum4; end
                    7'h10, 7'h12, 7'h13: begin
                        cmd_done <= 1'b0;
                        busy     <= 1'b1;
                        op       <= (cmd_funct7 == 7'h10) ? OP_EW :
                                    (cmd_funct7 == 7'h12) ? OP_SMSUM : OP_SMOUT;
                        src_a    <= cmd_rs1;
                        src_b    <= cmd_rs2;
                        issue    <= 3'd0;
                        retired  <= 3'd0;
                    end
                    7'h20: begin tr0 <= cmd_rs1; tr1 <= cmd_rs2; end
                    7'h21: begin tr2 <= cmd_rs1; tr3 <= cmd_rs2; end
                    7'h22: cmd_out <= {tr_b3, tr_b2, tr_b1, tr_b0};
                    default: ;
                endcase
            end

            // Softmax sum: one table value per lane, no requantization.
            if (busy && op == OP_SMSUM && v1) begin
                acc     <= acc + va;
                retired <= retired + 3'd1;
                if (retired == 3'd3) begin
                    busy     <= 1'b0;
                    cmd_done <= 1'b1;
                    cmd_out  <= acc + va;
                end
            end

            // Requantized lanes arrive in order; lane 0 ends up in byte 0.
            if (busy && op != OP_SMSUM && rq_valid) begin
                cmd_out <= {rq_q, cmd_out[31:8]};
                retired <= retired + 3'd1;
                if (retired == 3'd3) begin
                    busy     <= 1'b0;
                    cmd_done <= 1'b1;
                end
            end
        end
    end
endmodule
