`timescale 1ns / 1ps
// ============================================================================
// npu_gemm_v1.v
// NPU v1 GEMM Accelerator implementing docs/INTERFACE.md v0.2
//   - 8x8 output-stationary systolic array (9b x 9b signed PE, int32 acc)
//   - Parameterized A buffer (default A_CAP_BYTES = 65536 = 64 KB, 8 banks)
//   - Single B buffer (16 KB, 8 banks, supports K <= 2048)
//   - Hardware bit-exact gemmlowp double-rounding requantizer (npu_requant)
//   - AXI4 Master burst DMA (max 256 beats, 4KB boundary split, byte WSTRB)
//   - Blocking CMO on START (A/B/Bias writeback, C inv/flush), background GEMM,
//     blocking WAIT until final BVALID returning cycle count.
// ============================================================================
module npu_gemm_v1 #(
    parameter integer A_CAP_BYTES = 65536
) (
    input  wire        clk,
    input  wire        rst_n,

    // CFU command interface (funct3 == 6 routed here)
    input  wire        cmd_valid,
    input  wire [6:0]  cmd_funct7,
    input  wire [31:0] cmd_rs1,
    input  wire [31:0] cmd_rs2,
    output reg         cmd_done,
    output reg  [31:0] cmd_out,

    // Cache Maintenance Operation (CMO) interface to Backend_top
    output reg         cmo_req_o,
    output reg  [1:0]  cmo_op_o,    // 01=WB, 10=FLUSH, 11=INV
    output reg  [31:0] cmo_addr_o,
    input  wire        cmo_done_i,

    // AXI4 Master Interface (32-bit data)
    output reg  [31:0] M_AXI_AWADDR,
    output reg  [7:0]  M_AXI_AWLEN,
    output wire [2:0]  M_AXI_AWSIZE,
    output wire [1:0]  M_AXI_AWBURST,
    output wire        M_AXI_AWLOCK,
    output wire [3:0]  M_AXI_AWCACHE,
    output wire [2:0]  M_AXI_AWPROT,
    output wire [3:0]  M_AXI_AWQOS,
    output wire [15:0] M_AXI_AWUSER,
    output reg         M_AXI_AWVALID,
    input  wire        M_AXI_AWREADY,

    output reg  [31:0] M_AXI_WDATA,
    output reg  [3:0]  M_AXI_WSTRB,
    output reg         M_AXI_WLAST,
    output reg         M_AXI_WVALID,
    input  wire        M_AXI_WREADY,

    input  wire [1:0]  M_AXI_BRESP,
    input  wire        M_AXI_BVALID,
    output wire        M_AXI_BREADY,

    output reg  [31:0] M_AXI_ARADDR,
    output reg  [7:0]  M_AXI_ARLEN,
    output wire [2:0]  M_AXI_ARSIZE,
    output wire [1:0]  M_AXI_ARBURST,
    output wire        M_AXI_ARLOCK,
    output wire [3:0]  M_AXI_ARCACHE,
    output wire [2:0]  M_AXI_ARPROT,
    output wire [3:0]  M_AXI_ARQOS,
    output wire [15:0] M_AXI_ARUSER,
    output reg         M_AXI_ARVALID,
    input  wire        M_AXI_ARREADY,

    input  wire [31:0] M_AXI_RDATA,
    input  wire [1:0]  M_AXI_RRESP,
    input  wire        M_AXI_RLAST,
    input  wire        M_AXI_RVALID,
    output reg         M_AXI_RREADY
);

    localparam integer A_BANK_WORDS = A_CAP_BYTES / 32; // 2048 for 64KB
    localparam integer A_ADDR_W     = $clog2(A_BANK_WORDS); // 11 for 2048
    localparam integer B_BANK_WORDS = 512;              // 2KB/bank -> K <= 2048
    localparam integer B_ADDR_W     = 9;
    localparam [31:0]  NPU_ID_VAL   = 32'h4E50_5531;    // "NPU1"

    // Fixed AXI4 attributes
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_BREADY  = 1'b1;

    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    // CMO encodings (must match Backend_top.v)
    localparam [1:0] CMO_WB  = 2'b01;
    localparam [1:0] CMO_FL  = 2'b10;
    localparam [1:0] CMO_INV = 2'b11;

    // funct7 command opcodes (docs/INTERFACE.md §3)
    localparam [6:0] OP_RESET      = 7'h00;
    localparam [6:0] OP_SET_DIM    = 7'h01;
    localparam [6:0] OP_SET_A      = 7'h02;
    localparam [6:0] OP_SET_B      = 7'h03;
    localparam [6:0] OP_SET_C      = 7'h04;
    localparam [6:0] OP_SET_BIAS   = 7'h05;
    localparam [6:0] OP_SET_OFFSET = 7'h06;
    localparam [6:0] OP_SET_QMUL   = 7'h07;
    localparam [6:0] OP_SET_QOUT   = 7'h08;
    localparam [6:0] OP_SET_CTRL   = 7'h09;
    localparam [6:0] OP_START      = 7'h10;
    localparam [6:0] OP_STATUS     = 7'h11;
    localparam [6:0] OP_WAIT       = 7'h12;
    localparam [6:0] OP_CAP        = 7'h1E;
    localparam [6:0] OP_ID         = 7'h1F;

    // ------------------------------------------------------------------------
    // Configuration registers (written by SET_*, retained across START)
    // ------------------------------------------------------------------------
    reg [15:0] reg_M, reg_N, reg_K;
    reg [31:0] reg_A_addr, reg_lda;
    reg [31:0] reg_B_addr, reg_ldb;
    reg [31:0] reg_C_addr, reg_ldc;
    reg [31:0] reg_bias_addr;
    reg signed [31:0] reg_offA, reg_offB;
    reg signed [31:0] reg_mul, reg_shift;
    reg signed [31:0] reg_out_off;
    reg signed [15:0] reg_act_min, reg_act_max;
    reg [4:0]  reg_ctrl;

    // Latched job registers (active during background execution)
    reg [15:0] job_M, job_N, job_K;
    reg [10:0] job_K_words;       // ceil(K/4), max 512
    reg [4:0]  job_num_mb;        // ceil(M/8), max 16
    reg [9:0]  job_num_nb;        // ceil(N/8), max 512
    reg [31:0] job_A_addr, job_lda;
    reg [31:0] job_B_addr, job_ldb;
    reg [31:0] job_C_addr, job_ldc;
    reg [31:0] job_bias_addr;
    reg        job_overlap;       // SET_CTRL[4], latched alongside the job
    reg signed [9:0]  job_offA, job_offB;
    reg signed [31:0] job_mul, job_shift;
    reg signed [31:0] job_out_off;
    reg signed [15:0] job_act_min, job_act_max;

    reg        busy_r;
    reg [2:0]  err_r;             // {err_axi, err_dim, err_align}
    reg [31:0] gemm_cycles_r;

    // ------------------------------------------------------------------------
    // 8-bank A Buffer (64 KB default) and 8-bank B Buffer (16 KB)
    //   Inferred as Xilinx Block RAM (no reset on memory arrays)
    // ------------------------------------------------------------------------
    reg  [7:0]          a_we;
    reg  [A_ADDR_W-1:0] a_waddr;
    reg  [31:0]         a_wdata;
    reg  [A_ADDR_W-1:0] a_raddr;
    wire [31:0]         a_rdata [0:7];

    reg  [7:0]          b_we;
    reg  [B_ADDR_W-1:0] b_waddr;
    reg  [31:0]         b_wdata;
    reg  [B_ADDR_W-1:0] b_raddr;
    wire [31:0]         b_rdata [0:7];

    genvar gb;
    generate
        for (gb = 0; gb < 8; gb = gb + 1) begin : g_buf
            (* ram_style = "block" *) reg [31:0] a_mem [0:A_BANK_WORDS-1];
            (* ram_style = "block" *) reg [31:0] b_mem [0:B_BANK_WORDS-1];
            reg [31:0] a_dout_r;
            reg [31:0] b_dout_r;

            always @(posedge clk) begin
                if (a_we[gb]) a_mem[a_waddr] <= a_wdata;
                a_dout_r <= a_mem[a_raddr];
            end
            always @(posedge clk) begin
                if (b_we[gb]) b_mem[b_waddr] <= b_wdata;
                b_dout_r <= b_mem[b_raddr];
            end

            assign a_rdata[gb] = a_dout_r;
            assign b_rdata[gb] = b_dout_r;
        end
    endgenerate

    // Bias register file (8 x int32 for current nb tile)
    reg signed [31:0] bias_reg [0:7];

    // ------------------------------------------------------------------------
    // 8x8 Output-Stationary Systolic Array
    // ------------------------------------------------------------------------
    reg        sa_clear;
    reg        sa_en;
    reg  [1:0] sa_byte_sel;
    reg        sa_feed_valid;
    reg  [3:0] cur_m_valid;   // 1..8
    reg  [3:0] cur_n_valid;   // 1..8

    wire [8*9-1:0] sa_a_flat;
    wire [8*9-1:0] sa_b_flat;

    generate
        for (gb = 0; gb < 8; gb = gb + 1) begin : g_feed
            wire [7:0] a_byte_w = (sa_byte_sel == 2'd0) ? a_rdata[gb][ 7: 0] :
                                  (sa_byte_sel == 2'd1) ? a_rdata[gb][15: 8] :
                                  (sa_byte_sel == 2'd2) ? a_rdata[gb][23:16] :
                                                          a_rdata[gb][31:24];
            wire [7:0] b_byte_w = (sa_byte_sel == 2'd0) ? b_rdata[gb][ 7: 0] :
                                  (sa_byte_sel == 2'd1) ? b_rdata[gb][15: 8] :
                                  (sa_byte_sel == 2'd2) ? b_rdata[gb][23:16] :
                                                          b_rdata[gb][31:24];
            wire signed [9:0] a_ext_w = {{2{a_byte_w[7]}}, a_byte_w} + job_offA;
            wire signed [9:0] b_ext_w = {{2{b_byte_w[7]}}, b_byte_w} + job_offB;

            wire signed [8:0] a_val_w = (sa_feed_valid && (gb < cur_m_valid)) ? a_ext_w[8:0] : 9'sd0;
            wire signed [8:0] b_val_w = (sa_feed_valid && (gb < cur_n_valid)) ? b_ext_w[8:0] : 9'sd0;

            assign sa_a_flat[gb*9 +: 9] = a_val_w;
            assign sa_b_flat[gb*9 +: 9] = b_val_w;
        end
    endgenerate

    reg  [2:0]         dr_r, dr_c;
    wire [2:0]         sa_rd_r = dr_r;
    wire [2:0]         sa_rd_c = dr_c;
    wire signed [31:0] sa_rd_acc;

    npu_sa_8x8 u_sa (
        .clk   (clk),
        .rst_n (rst_n),
        .clear (sa_clear),
        .en    (sa_en),
        .a_flat(sa_a_flat),
        .b_flat(sa_b_flat),
        .rd_r  (sa_rd_r),
        .rd_c  (sa_rd_c),
        .rd_acc(sa_rd_acc)
    );

    // ------------------------------------------------------------------------
    // Requant Pipeline (4-stage, bit-exact gemmlowp)
    //   sa_rd_r/c issued on cycle T -> sa_rd_acc valid on cycle T+1
    //   -> req_in_valid on T+1 -> req_out_valid on T+5
    // ------------------------------------------------------------------------
    reg        dr_v1;
    reg  [2:0] dr_r1, dr_c1;
    reg  [2:0] rq_r_pipe [0:3];
    reg  [2:0] rq_c_pipe [0:3];

    wire signed [31:0] req_in_acc = sa_rd_acc + bias_reg[dr_c1];
    wire               req_out_valid;
    wire signed [7:0]  req_out_q;

    npu_requant u_requant (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (dr_v1),
        .in_acc    (req_in_acc),
        .in_mul    (job_mul),
        .in_shift  (job_shift),
        .in_out_off(job_out_off),
        .in_act_min(job_act_min),
        .in_act_max(job_act_max),
        .out_valid (req_out_valid),
        .out_q     (req_out_q)
    );

    // 8x8 int8 output tile staging buffer
    reg [7:0] c_tile_q [0:7][0:7];

    always @(posedge clk) begin
        rq_r_pipe[0] <= dr_r1;
        rq_c_pipe[0] <= dr_c1;
        rq_r_pipe[1] <= rq_r_pipe[0];
        rq_c_pipe[1] <= rq_c_pipe[0];
        rq_r_pipe[2] <= rq_r_pipe[1];
        rq_c_pipe[2] <= rq_c_pipe[1];
        rq_r_pipe[3] <= rq_r_pipe[2];
        rq_c_pipe[3] <= rq_c_pipe[2];
        if (req_out_valid) begin
            c_tile_q[rq_r_pipe[3]][rq_c_pipe[3]] <= req_out_q;
        end
    end

    // ------------------------------------------------------------------------
    // Front-end Command + Blocking CMO FSM (handles CFU commands)
    // ------------------------------------------------------------------------
    localparam [2:0] CF_IDLE      = 3'd0;
    localparam [2:0] CF_CMO_PREP  = 3'd1;
    localparam [2:0] CF_CMO_ISSUE = 3'd2;
    localparam [2:0] CF_CMO_WAIT  = 3'd3;
    localparam [2:0] CF_WAIT_BG   = 3'd4;

    reg [2:0]  cf_state;
    reg [1:0]  cmo_phase;       // 0=A, 1=B, 2=Bias, 3=C
    reg [31:0] cmo_range_start;
    reg [31:0] cmo_range_end;   // exclusive
    reg [31:0] cmo_line_cur;
    reg        cmo_is_c;
    reg        cmo_c_tight;     // ldc == N
    reg        bg_kick;

    // Validation wires for START
    wire [10:0] start_K_words  = (reg_K + 16'd3) >> 2;
    wire [4:0]  start_num_mb   = (reg_M + 16'd7) >> 3;
    wire [15:0] start_a_words  = start_num_mb * start_K_words;
    wire        start_err_align = (reg_A_addr[1:0] != 2'b00) || (reg_lda[1:0] != 2'b00) ||
                                  (reg_B_addr[1:0] != 2'b00) || (reg_ldb[1:0] != 2'b00) ||
                                  (reg_C_addr[1:0] != 2'b00) || (reg_ldc[1:0] != 2'b00) ||
                                  ((reg_bias_addr != 32'd0) && (reg_bias_addr[1:0] != 2'b00));
    wire        start_err_dim   = (reg_M == 16'd0) || (reg_N == 16'd0) || (reg_K == 16'd0) ||
                                  (reg_M > 16'd128) || (reg_N > 16'd4096) || (reg_K > 16'd2048) ||
                                  (start_a_words > A_BANK_WORDS[15:0]);

    // ------------------------------------------------------------------------
    // Background GEMM + AXI4 DMA FSM
    // ------------------------------------------------------------------------
    localparam [3:0] G_IDLE        = 4'd0;
    localparam [3:0] G_DMA_RD_INIT = 4'd1;
    localparam [3:0] G_DMA_RD_AR   = 4'd2;
    localparam [3:0] G_DMA_RD_DATA = 4'd3;
    localparam [3:0] G_NB_INIT     = 4'd4;
    localparam [3:0] G_MB_INIT     = 4'd5;
    localparam [3:0] G_COMP_PRE    = 4'd6;
    localparam [3:0] G_COMP        = 4'd7;
    localparam [3:0] G_DRAIN       = 4'd8;
    localparam [3:0] G_DRAIN_WAIT  = 4'd9;

    // The store engine owns c_tile_q from handoff until the last BRESP.
    // It can run concurrently with the next M tile's systolic array, but
    // never with an AXI read, a change to cur_n_valid, or a new drain.
    localparam [3:0] W_IDLE        = 4'd0;
    localparam [3:0] G_WR_INIT     = 4'd10;
    localparam [3:0] G_WR_AW       = 4'd11;
    localparam [3:0] G_WR_W        = 4'd12;
    localparam [3:0] G_WR_B        = 4'd13;

    reg [3:0]  g_state;
    reg [1:0]  dma_target;      // 0=A, 1=Bias, 2=B

    // Tile counters
    reg [9:0]  cur_nb;
    reg [4:0]  cur_mb;
    reg [15:0] cur_n_base;      // cur_nb * 8
    reg [7:0]  cur_m_base;      // cur_mb * 8
    reg [A_ADDR_W-1:0] cur_a_mb_base; // cur_mb * job_K_words

    // Row DMA counters
    reg [7:0]  dma_row_idx;     // 0..M-1 for A, 0..n_valid-1 for B
    reg [7:0]  dma_row_total;
    reg [31:0] dma_row_base_addr;
    reg [31:0] dma_row_stride;
    reg [31:0] dma_cur_addr;
    reg [10:0] dma_rem_words;
    reg [10:0] dma_word_idx;
    reg [8:0]  dma_burst_len;   // 1..256
    reg [A_ADDR_W-1:0] dma_a_row_base; // (dma_row_idx >> 3) * job_K_words

    // K counters are unsigned, at most 512 words. Resize by assignment:
    // a direct [A_ADDR_W-1:0] slice reads past bit 10 on 128/256 KiB A.
    wire [A_ADDR_W-1:0] a_word_offset = dma_word_idx;
    wire [A_ADDR_W-1:0] a_row_words   = job_K_words;

    // Compute & drain counters
    reg [12:0] comp_cyc;
    reg [12:0] comp_last;       // job_K + 13
    reg [2:0]  dr_wait_cnt;

    // C writeback counters
    reg [3:0]  wr_state;
    reg [3:0]  wr_m_valid; // producer may advance to a shorter M tile
    reg [2:0]  wr_row_idx;
    reg [31:0] wr_row_addr;
    reg [31:0] wr_cur_addr;
    reg        wr_need_w1;
    reg        wr_two_beat;     // single 2-beat burst
    reg        wr_beat_idx;     // 0 or 1
    reg        wr_second_split; // 4KB boundary split: need second 1-beat burst

    // Burst length helper (max 256 beats, never cross 4KB boundary)
    wire [10:0] words_to_4kb = 11'd1024 - {1'b0, dma_cur_addr[11:2]};
    wire [10:0] cap_256      = (dma_rem_words > 11'd256) ? 11'd256 : dma_rem_words;
    wire [10:0] next_blen    = (cap_256 > words_to_4kb) ? words_to_4kb : cap_256;

    // WSTRB helpers for C row write
    wire [3:0] strb_w0 = (cur_n_valid >= 4'd4) ? 4'b1111 :
                         (cur_n_valid == 4'd3) ? 4'b0111 :
                         (cur_n_valid == 4'd2) ? 4'b0011 : 4'b0001;
    wire [3:0] strb_w1 = (cur_n_valid >= 4'd8) ? 4'b1111 :
                         (cur_n_valid == 4'd7) ? 4'b0111 :
                         (cur_n_valid == 4'd6) ? 4'b0011 : 4'b0001;

    wire [31:0] c_word0 = {c_tile_q[wr_row_idx][3], c_tile_q[wr_row_idx][2],
                           c_tile_q[wr_row_idx][1], c_tile_q[wr_row_idx][0]};
    wire [31:0] c_word1 = {c_tile_q[wr_row_idx][7], c_tile_q[wr_row_idx][6],
                           c_tile_q[wr_row_idx][5], c_tile_q[wr_row_idx][4]};

    integer ii;

    // ------------------------------------------------------------------------
    // Front-end CFU & CMO FSM
    // ------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cmd_done        <= 1'b0;
            cmd_out         <= 32'd0;
            cmo_req_o       <= 1'b0;
            cmo_op_o        <= 2'b00;
            cmo_addr_o      <= 32'd0;
            cf_state        <= CF_IDLE;
            cmo_phase       <= 2'd0;
            cmo_range_start <= 32'd0;
            cmo_range_end   <= 32'd0;
            cmo_line_cur    <= 32'd0;
            cmo_is_c        <= 1'b0;
            cmo_c_tight     <= 1'b0;
            bg_kick         <= 1'b0;

            reg_M           <= 16'd0;
            reg_N           <= 16'd0;
            reg_K           <= 16'd0;
            reg_A_addr      <= 32'd0;
            reg_lda         <= 32'd0;
            reg_B_addr      <= 32'd0;
            reg_ldb         <= 32'd0;
            reg_C_addr      <= 32'd0;
            reg_ldc         <= 32'd0;
            reg_bias_addr   <= 32'd0;
            reg_offA        <= 32'sd0;
            reg_offB        <= 32'sd0;
            reg_mul         <= 32'sd0;
            reg_shift       <= 32'sd0;
            reg_out_off     <= 32'sd0;
            reg_act_min     <= -16'sd128;
            reg_act_max     <= 16'sd127;
            reg_ctrl        <= 5'b00101;
            err_r[1:0]      <= 2'b00;
        end else begin
            cmd_done  <= 1'b0;
            cmo_req_o <= 1'b0;
            bg_kick   <= 1'b0;

            case (cf_state)
                CF_IDLE: begin
                    if (cmd_valid) begin
                        case (cmd_funct7)
                            OP_RESET: begin
                                reg_M         <= 16'd0;
                                reg_N         <= 16'd0;
                                reg_K         <= 16'd0;
                                reg_ctrl      <= 5'b00101;
                                err_r[1:0]    <= 2'b00;
                                cmd_out       <= 32'd0;
                                cmd_done      <= 1'b1;
                            end
                            OP_SET_DIM: begin
                                reg_M    <= cmd_rs1[15:0];
                                reg_N    <= cmd_rs1[31:16];
                                reg_K    <= cmd_rs2[15:0];
                                cmd_out  <= 32'd0;
                                cmd_done <= 1'b1;
                            end
                            OP_SET_A: begin
                                reg_A_addr <= cmd_rs1;
                                reg_lda    <= cmd_rs2;
                                cmd_out    <= 32'd0;
                                cmd_done   <= 1'b1;
                            end
                            OP_SET_B: begin
                                reg_B_addr <= cmd_rs1;
                                reg_ldb    <= cmd_rs2;
                                cmd_out    <= 32'd0;
                                cmd_done   <= 1'b1;
                            end
                            OP_SET_C: begin
                                reg_C_addr <= cmd_rs1;
                                reg_ldc    <= cmd_rs2;
                                cmd_out    <= 32'd0;
                                cmd_done   <= 1'b1;
                            end
                            OP_SET_BIAS: begin
                                reg_bias_addr <= cmd_rs1;
                                cmd_out       <= 32'd0;
                                cmd_done      <= 1'b1;
                            end
                            OP_SET_OFFSET: begin
                                reg_offA <= cmd_rs1;
                                reg_offB <= cmd_rs2;
                                cmd_out  <= 32'd0;
                                cmd_done <= 1'b1;
                            end
                            OP_SET_QMUL: begin
                                reg_mul   <= cmd_rs1;
                                reg_shift <= cmd_rs2;
                                cmd_out   <= 32'd0;
                                cmd_done  <= 1'b1;
                            end
                            OP_SET_QOUT: begin
                                reg_out_off <= cmd_rs1;
                                reg_act_min <= cmd_rs2[15:0];
                                reg_act_max <= cmd_rs2[31:16];
                                cmd_out     <= 32'd0;
                                cmd_done    <= 1'b1;
                            end
                            OP_SET_CTRL: begin
                                reg_ctrl <= cmd_rs1[4:0];
                                cmd_out  <= 32'd0;
                                cmd_done <= 1'b1;
                            end
                            OP_STATUS: begin
                                cmd_out  <= {21'd0, err_r, 7'd0, busy_r};
                                cmd_done <= 1'b1;
                            end
                            OP_CAP: begin
                                cmd_out  <= A_CAP_BYTES[31:0];
                                cmd_done <= 1'b1;
                            end
                            OP_ID: begin
                                cmd_out  <= NPU_ID_VAL;
                                cmd_done <= 1'b1;
                            end
                            OP_WAIT: begin
                                if (!busy_r) begin
                                    cmd_out  <= gemm_cycles_r;
                                    cmd_done <= 1'b1;
                                end else begin
                                    cf_state <= CF_WAIT_BG;
                                end
                            end
                            OP_START: begin
                                err_r[1:0] <= {start_err_dim, start_err_align};
                                if (start_err_align || start_err_dim || busy_r) begin
                                    cmd_out  <= 32'd0;
                                    cmd_done <= 1'b1;
                                end else begin
                                    cmo_phase <= 2'd0;
                                    cf_state  <= CF_CMO_PREP;
                                end
                            end
                            default: begin
                                cmd_out  <= 32'd0;
                                cmd_done <= 1'b1;
                            end
                        endcase
                    end
                end

                CF_CMO_PREP: begin
                    // Decide range for current cmo_phase: 0=A, 1=B, 2=Bias, 3=C
                    if (cmo_phase == 2'd0) begin
                        if (reg_ctrl[0]) begin
                            cmo_range_start <= reg_A_addr;
                            cmo_range_end   <= reg_A_addr + (reg_M - 16'd1) * reg_lda + {16'd0, reg_K};
                            cmo_line_cur    <= {reg_A_addr[31:5], 5'd0};
                            cmo_is_c        <= 1'b0;
                            cf_state        <= CF_CMO_ISSUE;
                        end else begin
                            cmo_phase <= 2'd1;
                        end
                    end else if (cmo_phase == 2'd1) begin
                        if (reg_ctrl[1]) begin
                            cmo_range_start <= reg_B_addr;
                            cmo_range_end   <= reg_B_addr + (reg_N - 16'd1) * reg_ldb + {16'd0, reg_K};
                            cmo_line_cur    <= {reg_B_addr[31:5], 5'd0};
                            cmo_is_c        <= 1'b0;
                            cf_state        <= CF_CMO_ISSUE;
                        end else begin
                            cmo_phase <= 2'd2;
                        end
                    end else if (cmo_phase == 2'd2) begin
                        if ((reg_bias_addr != 32'd0) && (reg_ctrl[0] || reg_ctrl[1])) begin
                            cmo_range_start <= reg_bias_addr;
                            cmo_range_end   <= reg_bias_addr + {14'd0, reg_N, 2'b00};
                            cmo_line_cur    <= {reg_bias_addr[31:5], 5'd0};
                            cmo_is_c        <= 1'b0;
                            cf_state        <= CF_CMO_ISSUE;
                        end else begin
                            cmo_phase <= 2'd3;
                        end
                    end else begin
                        if (reg_ctrl[2]) begin
                            cmo_range_start <= reg_C_addr;
                            cmo_range_end   <= reg_C_addr + (reg_M - 16'd1) * reg_ldc + {16'd0, reg_N};
                            cmo_line_cur    <= {reg_C_addr[31:5], 5'd0};
                            cmo_is_c        <= 1'b1;
                            cmo_c_tight     <= (reg_ldc == {16'd0, reg_N});
                            cf_state        <= CF_CMO_ISSUE;
                        end else begin
                            // All CMO done: kick background GEMM and release CPU
                            bg_kick  <= 1'b1;
                            cmd_out  <= 32'd0;
                            cmd_done <= 1'b1;
                            cf_state <= CF_IDLE;
                        end
                    end
                end

                CF_CMO_ISSUE: begin
                    if (cmo_line_cur < cmo_range_end) begin
                        cmo_req_o  <= 1'b1;
                        cmo_addr_o <= cmo_line_cur;
                        if (cmo_is_c) begin
                            if (cmo_c_tight &&
                                (cmo_line_cur >= cmo_range_start) &&
                                ((cmo_line_cur + 32'd32) <= cmo_range_end)) begin
                                cmo_op_o <= CMO_INV;
                            end else begin
                                cmo_op_o <= CMO_FL;
                            end
                        end else begin
                            cmo_op_o <= CMO_WB;
                        end
                        cf_state <= CF_CMO_WAIT;
                    end else begin
                        if (cmo_phase == 2'd3) begin
                            bg_kick  <= 1'b1;
                            cmd_out  <= 32'd0;
                            cmd_done <= 1'b1;
                            cf_state <= CF_IDLE;
                        end else begin
                            cmo_phase <= cmo_phase + 2'd1;
                            cf_state  <= CF_CMO_PREP;
                        end
                    end
                end

                CF_CMO_WAIT: begin
                    if (cmo_done_i) begin
                        cmo_line_cur <= cmo_line_cur + 32'd32;
                        cf_state     <= CF_CMO_ISSUE;
                    end else begin
                        cmo_req_o <= 1'b1; // hold req until done (matches Lab 5)
                    end
                end

                CF_WAIT_BG: begin
                    if (!busy_r) begin
                        cmd_out  <= gemm_cycles_r;
                        cmd_done <= 1'b1;
                        cf_state <= CF_IDLE;
                    end
                end

                default: cf_state <= CF_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------------
    // Background GEMM + AXI4 DMA FSM
    // ------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            g_state           <= G_IDLE;
            busy_r            <= 1'b0;
            err_r[2]          <= 1'b0;
            gemm_cycles_r     <= 32'd0;

            job_M             <= 16'd0;
            job_N             <= 16'd0;
            job_K             <= 16'd0;
            job_K_words       <= 11'd0;
            job_num_mb        <= 5'd0;
            job_num_nb        <= 10'd0;
            job_A_addr        <= 32'd0;
            job_lda           <= 32'd0;
            job_B_addr        <= 32'd0;
            job_ldb           <= 32'd0;
            job_C_addr        <= 32'd0;
            job_ldc           <= 32'd0;
            job_bias_addr     <= 32'd0;
            job_overlap       <= 1'b0;
            job_offA          <= 10'sd0;
            job_offB          <= 10'sd0;
            job_mul           <= 32'sd0;
            job_shift         <= 32'sd0;
            job_out_off       <= 32'sd0;
            job_act_min       <= -16'sd128;
            job_act_max       <= 16'sd127;

            M_AXI_ARADDR      <= 32'd0;
            M_AXI_ARLEN       <= 8'd0;
            M_AXI_ARVALID     <= 1'b0;
            M_AXI_RREADY      <= 1'b0;
            M_AXI_AWADDR      <= 32'd0;
            M_AXI_AWLEN       <= 8'd0;
            M_AXI_AWVALID     <= 1'b0;
            M_AXI_WDATA       <= 32'd0;
            M_AXI_WSTRB       <= 4'b0000;
            M_AXI_WLAST       <= 1'b0;
            M_AXI_WVALID      <= 1'b0;

            a_we              <= 8'd0;
            a_waddr           <= {A_ADDR_W{1'b0}};
            a_wdata           <= 32'd0;
            a_raddr           <= {A_ADDR_W{1'b0}};
            b_we              <= 8'd0;
            b_waddr           <= {B_ADDR_W{1'b0}};
            b_wdata           <= 32'd0;
            b_raddr           <= {B_ADDR_W{1'b0}};

            sa_clear          <= 1'b0;
            sa_en             <= 1'b0;
            sa_byte_sel       <= 2'd0;
            sa_feed_valid     <= 1'b0;
            dr_v1             <= 1'b0;
            dr_r1             <= 3'd0;
            dr_c1             <= 3'd0;

            cur_nb            <= 10'd0;
            cur_mb            <= 5'd0;
            cur_n_base        <= 16'd0;
            cur_m_base        <= 8'd0;
            cur_m_valid       <= 4'd0;
            cur_n_valid       <= 4'd0;
            cur_a_mb_base     <= {A_ADDR_W{1'b0}};

            dma_target        <= 2'd0;
            dma_row_idx       <= 8'd0;
            dma_row_total     <= 8'd0;
            dma_row_base_addr <= 32'd0;
            dma_row_stride    <= 32'd0;
            dma_cur_addr      <= 32'd0;
            dma_rem_words     <= 11'd0;
            dma_word_idx      <= 11'd0;
            dma_burst_len     <= 9'd0;
            dma_a_row_base    <= {A_ADDR_W{1'b0}};

            comp_cyc          <= 13'd0;
            comp_last         <= 13'd0;
            dr_r              <= 3'd0;
            dr_c              <= 3'd0;
            dr_wait_cnt       <= 3'd0;

            wr_state          <= W_IDLE;
            wr_m_valid        <= 4'd0;
            wr_row_idx        <= 3'd0;
            wr_row_addr       <= 32'd0;
            wr_cur_addr       <= 32'd0;
            wr_need_w1        <= 1'b0;
            wr_two_beat       <= 1'b0;
            wr_beat_idx       <= 1'b0;
            wr_second_split   <= 1'b0;

            for (ii = 0; ii < 8; ii = ii + 1) bias_reg[ii] <= 32'sd0;
        end else begin
            // Default 1-cycle strobes
            a_we     <= 8'd0;
            b_we     <= 8'd0;
            sa_clear <= 1'b0;
            sa_en    <= 1'b0;
            dr_v1    <= 1'b0;

            if (busy_r) begin
                gemm_cycles_r <= gemm_cycles_r + 32'd1;
            end

            // Reset err_axi on OP_RESET
            if (cf_state == CF_IDLE && cmd_valid && cmd_funct7 == OP_RESET) begin
                err_r[2] <= 1'b0;
            end

            case (g_state)
                G_IDLE: begin
                    if (bg_kick) begin
                        busy_r            <= 1'b1;
                        err_r[2]          <= 1'b0;
                        gemm_cycles_r     <= 32'd0;

                        job_M             <= reg_M;
                        job_N             <= reg_N;
                        job_K             <= reg_K;
                        job_K_words       <= (reg_K + 16'd3) >> 2;
                        job_num_mb        <= (reg_M + 16'd7) >> 3;
                        job_num_nb        <= (reg_N + 16'd7) >> 3;
                        job_A_addr        <= reg_A_addr;
                        job_lda           <= reg_lda;
                        job_B_addr        <= reg_B_addr;
                        job_ldb           <= reg_ldb;
                        job_C_addr        <= reg_C_addr;
                        job_ldc           <= reg_ldc;
                        job_bias_addr     <= reg_bias_addr;
                        job_overlap       <= reg_ctrl[4];
                        job_offA          <= reg_offA[9:0];
                        job_offB          <= reg_offB[9:0];
                        job_mul           <= reg_mul;
                        job_shift         <= reg_shift;
                        job_out_off       <= reg_out_off;
                        job_act_min       <= reg_act_min;
                        job_act_max       <= reg_act_max;

                        // Kick off DMA load of entire A (M rows x K_words)
                        dma_target        <= 2'd0;
                        dma_row_idx       <= 8'd0;
                        dma_row_total     <= reg_M[7:0];
                        dma_row_base_addr <= reg_A_addr;
                        dma_row_stride    <= reg_lda;
                        dma_cur_addr      <= reg_A_addr;
                        dma_rem_words     <= (reg_K + 16'd3) >> 2;
                        dma_word_idx      <= 11'd0;
                        dma_a_row_base    <= {A_ADDR_W{1'b0}};
                        g_state           <= G_DMA_RD_INIT;
                    end
                end

                // ------------------------------------------------------------
                // Shared AXI4 Burst Read Engine (A, Bias, B)
                // ------------------------------------------------------------
                G_DMA_RD_INIT: begin
                    M_AXI_ARADDR  <= dma_cur_addr;
                    M_AXI_ARLEN   <= next_blen[7:0] - 8'd1;
                    M_AXI_ARVALID <= 1'b1;
                    dma_burst_len <= next_blen[8:0];
                    g_state       <= G_DMA_RD_AR;
                end

                G_DMA_RD_AR: begin
                    if (M_AXI_ARVALID && M_AXI_ARREADY) begin
                        M_AXI_ARVALID <= 1'b0;
                        M_AXI_RREADY  <= 1'b1;
                        g_state       <= G_DMA_RD_DATA;
                    end
                end

                G_DMA_RD_DATA: begin
                    if (M_AXI_RVALID && M_AXI_RREADY) begin
                        if (M_AXI_RRESP[1]) err_r[2] <= 1'b1;

                        if (dma_target == 2'd0) begin
                            // Write to A bank (dma_row_idx[2:0])
                            a_we    <= (8'd1 << dma_row_idx[2:0]);
                            a_waddr <= dma_a_row_base + a_word_offset;
                            a_wdata <= M_AXI_RDATA;
                        end else if (dma_target == 2'd1) begin
                            // Write to Bias register file
                            bias_reg[dma_word_idx[2:0]] <= M_AXI_RDATA;
                        end else begin
                            // Write to B bank (dma_row_idx[2:0])
                            b_we    <= (8'd1 << dma_row_idx[2:0]);
                            b_waddr <= dma_word_idx[B_ADDR_W-1:0];
                            b_wdata <= M_AXI_RDATA;
                        end

                        dma_word_idx <= dma_word_idx + 11'd1;

                        if (M_AXI_RLAST) begin
                            M_AXI_RREADY <= 1'b0;
                            if (dma_rem_words > {2'd0, dma_burst_len}) begin
                                // More beats left in this row
                                dma_rem_words <= dma_rem_words - {2'd0, dma_burst_len};
                                dma_cur_addr  <= dma_cur_addr + {21'd0, dma_burst_len, 2'b00};
                                g_state       <= G_DMA_RD_INIT;
                            end else if (dma_target == 2'd1) begin
                                // Bias load done -> start loading B tile
                                dma_target        <= 2'd2;
                                dma_row_idx       <= 8'd0;
                                dma_row_total     <= {4'd0, cur_n_valid};
                                dma_row_base_addr <= job_B_addr + cur_n_base * job_ldb;
                                dma_row_stride    <= job_ldb;
                                dma_cur_addr      <= job_B_addr + cur_n_base * job_ldb;
                                dma_rem_words     <= job_K_words;
                                dma_word_idx      <= 11'd0;
                                g_state           <= G_DMA_RD_INIT;
                            end else if ((dma_row_idx + 8'd1) < dma_row_total) begin
                                // Next row of A or B
                                dma_row_idx       <= dma_row_idx + 8'd1;
                                dma_row_base_addr <= dma_row_base_addr + dma_row_stride;
                                dma_cur_addr      <= dma_row_base_addr + dma_row_stride;
                                dma_rem_words     <= job_K_words;
                                dma_word_idx      <= 11'd0;
                                if ((dma_target == 2'd0) && (dma_row_idx[2:0] == 3'd7)) begin
                                    dma_a_row_base <= dma_a_row_base + a_row_words;
                                end
                                g_state           <= G_DMA_RD_INIT;
                            end else if (dma_target == 2'd0) begin
                                // Entire A loaded -> start nb loop
                                cur_nb     <= 10'd0;
                                cur_n_base <= 16'd0;
                                g_state    <= G_NB_INIT;
                            end else begin
                                // Current B tile loaded -> start mb loop
                                cur_mb        <= 5'd0;
                                cur_m_base    <= 8'd0;
                                cur_a_mb_base <= {A_ADDR_W{1'b0}};
                                g_state       <= G_MB_INIT;
                            end
                        end
                    end
                end

                // ------------------------------------------------------------
                // Outer N-tile loop (loads Bias + B[nb*8 .. +7][0..K-1])
                // ------------------------------------------------------------
                G_NB_INIT: begin
                    if (cur_nb < job_num_nb) begin
                        cur_n_valid <= ((job_N - cur_n_base) >= 16'd8) ? 4'd8 : (job_N[3:0] - cur_n_base[3:0]);
                        for (ii = 0; ii < 8; ii = ii + 1) bias_reg[ii] <= 32'sd0;

                        if (job_bias_addr != 32'd0) begin
                            dma_target    <= 2'd1;
                            dma_cur_addr  <= job_bias_addr + {14'd0, cur_n_base, 2'b00};
                            dma_rem_words <= ((job_N - cur_n_base) >= 16'd8) ? 11'd8 : {7'd0, (job_N[3:0] - cur_n_base[3:0])};
                            dma_word_idx  <= 11'd0;
                            g_state       <= G_DMA_RD_INIT;
                        end else begin
                            dma_target        <= 2'd2;
                            dma_row_idx       <= 8'd0;
                            dma_row_total     <= ((job_N - cur_n_base) >= 16'd8) ? 8'd8 : {4'd0, (job_N[3:0] - cur_n_base[3:0])};
                            dma_row_base_addr <= job_B_addr + cur_n_base * job_ldb;
                            dma_row_stride    <= job_ldb;
                            dma_cur_addr      <= job_B_addr + cur_n_base * job_ldb;
                            dma_rem_words     <= job_K_words;
                            dma_word_idx      <= 11'd0;
                            g_state           <= G_DMA_RD_INIT;
                        end
                    end else begin
                        // All tiles complete and all BVALID received!
                        busy_r  <= 1'b0;
                        g_state <= G_IDLE;
                    end
                end

                // ------------------------------------------------------------
                // Inner M-tile loop (reuses A in BRAM across all nb)
                // ------------------------------------------------------------
                // Serial mode waits for the final B response of each tile.
                // With overlap, only the next M block may start early.
                G_MB_INIT: if (job_overlap || wr_state == W_IDLE) begin
                    if (cur_mb < job_num_mb) begin
                        cur_m_valid <= (({8'd0, cur_m_base} + 16'd8) <= job_M) ? 4'd8 : (job_M[3:0] - cur_m_base[3:0]);
                        sa_clear    <= 1'b1;
                        a_raddr     <= cur_a_mb_base;
                        b_raddr     <= {B_ADDR_W{1'b0}};
                        comp_cyc    <= 13'd0;
                        comp_last   <= job_K[12:0] + 13'd13;
                        g_state     <= G_COMP_PRE;
                    end else if (wr_state == W_IDLE) begin
                        // Wait for all rows before loading the next B tile.
                        cur_nb     <= cur_nb + 10'd1;
                        cur_n_base <= cur_n_base + 16'd8;
                        g_state    <= G_NB_INIT;
                    end
                end

                G_COMP_PRE: begin
                    // BRAM output for k=0 is ready at posedge entering G_COMP
                    sa_en         <= 1'b1;
                    sa_byte_sel   <= 2'd0;
                    sa_feed_valid <= 1'b1;
                    a_raddr       <= cur_a_mb_base;
                    b_raddr       <= {B_ADDR_W{1'b0}};
                    g_state       <= G_COMP;
                end

                G_COMP: begin
                    // Keep sa_en high through comp_cyc == comp_last, then turn off
                    sa_en <= (comp_cyc != comp_last);

                    // Prefetch BRAM word for comp_cyc + 2 (1-cycle registered a_raddr + 1-cycle BRAM)
                    if ((comp_cyc + 13'd2) < job_K[12:0]) begin
                        a_raddr <= cur_a_mb_base + ((comp_cyc + 13'd2) >> 2);
                        b_raddr <= ((comp_cyc + 13'd2) >> 2);
                    end

                    // Byte select & feed valid for comp_cyc + 1
                    if ((comp_cyc + 13'd1) < job_K[12:0]) begin
                        sa_byte_sel   <= comp_cyc[1:0] + 2'd1;
                        sa_feed_valid <= 1'b1;
                    end else begin
                        sa_feed_valid <= 1'b0;
                    end

                    if (comp_cyc == comp_last) begin
                        dr_r    <= 3'd0;
                        dr_c    <= 3'd0;
                        g_state <= G_DRAIN;
                    end else begin
                        comp_cyc <= comp_cyc + 13'd1;
                    end
                end

                // ------------------------------------------------------------
                // Drain 8x8 accumulators through bias + npu_requant -> c_tile_q
                // ------------------------------------------------------------
                // A slow writeback stalls here with the new accumulators
                // held in the PE array. Do not overwrite the previous C.
                G_DRAIN: if (wr_state == W_IDLE) begin
                    // sa_rd_r/c = dr_r/c combinationally -> sa_rd_acc & dr_v1/r1/c1 latch together
                    dr_v1 <= 1'b1;
                    dr_r1 <= dr_r;
                    dr_c1 <= dr_c;

                    if ({1'b0, dr_c} + 4'd1 < cur_n_valid) begin
                        dr_c <= dr_c + 3'd1;
                    end else begin
                        dr_c <= 3'd0;
                        if ({1'b0, dr_r} + 4'd1 < cur_m_valid) begin
                            dr_r <= dr_r + 3'd1;
                        end else begin
                            dr_wait_cnt <= 3'd5; // flush 4-stage requant + 1 cycle
                            g_state     <= G_DRAIN_WAIT;
                        end
                    end
                end

                G_DRAIN_WAIT: begin
                    if (dr_wait_cnt == 3'd0) begin
                        wr_row_idx  <= 3'd0;
                        wr_row_addr <= job_C_addr + {24'd0, cur_m_base} * job_ldc + {16'd0, cur_n_base};
                        wr_m_valid  <= cur_m_valid;
                        wr_state    <= G_WR_INIT;
                        cur_mb        <= cur_mb + 5'd1;
                        cur_m_base    <= cur_m_base + 8'd8;
                        cur_a_mb_base <= cur_a_mb_base + a_row_words;
                        g_state       <= G_MB_INIT;
                    end else begin
                        dr_wait_cnt <= dr_wait_cnt - 3'd1;
                    end
                end

                default: g_state <= G_IDLE;
            endcase

            // G_DRAIN_WAIT transfers ownership only while W_IDLE.
            // cur_n_valid remains pinned through the entire inner M loop.
            case (wr_state)
                W_IDLE: begin end
                G_WR_INIT: begin
                    wr_cur_addr <= wr_row_addr;
                    wr_need_w1  <= (cur_n_valid > 4'd4);
                    if ((cur_n_valid > 4'd4) && (wr_row_addr[11:2] != 10'h3FF)) begin
                        // Single 2-beat burst
                        M_AXI_AWADDR    <= wr_row_addr;
                        M_AXI_AWLEN     <= 8'd1;
                        M_AXI_AWVALID   <= 1'b1;
                        wr_two_beat     <= 1'b1;
                        wr_second_split <= 1'b0;
                        wr_beat_idx     <= 1'b0;
                    end else if (cur_n_valid > 4'd4) begin
                        // Crosses 4KB boundary: split into two 1-beat writes
                        M_AXI_AWADDR    <= wr_row_addr;
                        M_AXI_AWLEN     <= 8'd0;
                        M_AXI_AWVALID   <= 1'b1;
                        wr_two_beat     <= 1'b0;
                        wr_second_split <= 1'b1;
                        wr_beat_idx     <= 1'b0;
                    end else begin
                        // Single 1-beat write
                        M_AXI_AWADDR    <= wr_row_addr;
                        M_AXI_AWLEN     <= 8'd0;
                        M_AXI_AWVALID   <= 1'b1;
                        wr_two_beat     <= 1'b0;
                        wr_second_split <= 1'b0;
                        wr_beat_idx     <= 1'b0;
                    end
                    wr_state <= G_WR_AW;
                end

                G_WR_AW: begin
                    if (M_AXI_AWVALID && M_AXI_AWREADY) begin
                        M_AXI_AWVALID <= 1'b0;
                        M_AXI_WVALID  <= 1'b1;
                        M_AXI_WDATA   <= wr_beat_idx ? c_word1 : c_word0;
                        M_AXI_WSTRB   <= wr_beat_idx ? strb_w1 : strb_w0;
                        M_AXI_WLAST   <= wr_two_beat ? 1'b0 : 1'b1;
                        wr_state       <= G_WR_W;
                    end
                end

                G_WR_W: begin
                    if (M_AXI_WVALID && M_AXI_WREADY) begin
                        if (!M_AXI_WLAST) begin
                            // Second beat of 2-beat burst
                            M_AXI_WDATA <= c_word1;
                            M_AXI_WSTRB <= strb_w1;
                            M_AXI_WLAST <= 1'b1;
                        end else begin
                            M_AXI_WVALID <= 1'b0;
                            M_AXI_WLAST  <= 1'b0;
                            wr_state      <= G_WR_B;
                        end
                    end
                end

                G_WR_B: begin
                    if (M_AXI_BVALID) begin
                        if (M_AXI_BRESP[1]) err_r[2] <= 1'b1;
                        if (wr_second_split) begin
                            // Issue second 1-beat write after 4KB split
                            wr_second_split <= 1'b0;
                            wr_beat_idx     <= 1'b1;
                            M_AXI_AWADDR    <= wr_cur_addr + 32'd4;
                            M_AXI_AWLEN     <= 8'd0;
                            M_AXI_AWVALID   <= 1'b1;
                            wr_state         <= G_WR_AW;
                        end else if ({1'b0, wr_row_idx} + 4'd1 < wr_m_valid) begin
                            wr_row_idx  <= wr_row_idx + 3'd1;
                            wr_row_addr <= wr_row_addr + job_ldc;
                            wr_state     <= G_WR_INIT;
                        end else begin
                            wr_state <= W_IDLE;
                        end
                    end
                end

                default: wr_state <= W_IDLE;
            endcase
        end
    end

endmodule
