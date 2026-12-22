`timescale 1ns / 1ps
// ============================================================================
// NPU.v — Final Project BERT-Medium Accelerator Top (v1)
//   - funct3 == 3'd0: template scalar add (rs1 + rs2 + funct7)
//   - funct3 == 3'd6: npu_gemm_v1 (8x8 OS systolic array, 64KB A buffer,
//                     bit-exact gemmlowp requant, AXI4 burst DMA, HW CMO)
//   - funct3 == 3'd7: npu_vec (4-lane int8 vector unit for the Non-GEMM ops)
// ============================================================================
module NPU (
    input         clk,
    input         rst_n,

    // CPU Interface
    input  [31:0] rs1_i,
    input  [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input         NPU_start,
    output reg    NPU_done,

    input  [ 3:0] funct3_i,
    input  [31:0] funct7_i,

    // Hardware Cache Coherence (CMO) Interface to CPU_0 / Backend_top
    output        npu_cmo_req,
    output [ 1:0] npu_cmo_op,
    output [31:0] npu_cmo_addr,
    input         npu_cmo_done,

    // AXI4 Master Interface (M_AXI)
    output [31:0] M_AXI_AWADDR,
    output [ 7:0] M_AXI_AWLEN,
    output [ 2:0] M_AXI_AWSIZE,
    output [ 1:0] M_AXI_AWBURST,
    output        M_AXI_AWLOCK,
    output [ 3:0] M_AXI_AWCACHE,
    output [ 2:0] M_AXI_AWPROT,
    output [ 3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output        M_AXI_AWVALID,
    input         M_AXI_AWREADY,

    output [31:0] M_AXI_WDATA,
    output [ 3:0] M_AXI_WSTRB,
    output        M_AXI_WLAST,
    output        M_AXI_WVALID,
    input         M_AXI_WREADY,

    input  [ 1:0] M_AXI_BRESP,
    input         M_AXI_BVALID,
    output        M_AXI_BREADY,

    output [31:0] M_AXI_ARADDR,
    output [ 7:0] M_AXI_ARLEN,
    output [ 2:0] M_AXI_ARSIZE,
    output [ 1:0] M_AXI_ARBURST,
    output        M_AXI_ARLOCK,
    output [ 3:0] M_AXI_ARCACHE,
    output [ 2:0] M_AXI_ARPROT,
    output [ 3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output        M_AXI_ARVALID,
    input         M_AXI_ARREADY,

    input  [ 3:0] M_AXI_RID,
    input  [31:0] M_AXI_RDATA,
    input  [ 1:0] M_AXI_RRESP,
    input         M_AXI_RLAST,
    input         M_AXI_RVALID,
    output        M_AXI_RREADY
);

    localparam [1:0] S_IDLE      = 2'd0;
    localparam [1:0] S_WAIT_GEMM = 2'd1;
    localparam [1:0] S_SCALAR    = 2'd2;
    localparam [1:0] S_WAIT_VEC  = 2'd3;

    reg [1:0]  top_st;
    reg [31:0] scalar_res;

    wire        gemm_cmd_valid = (top_st == S_IDLE) && NPU_start && (funct3_i[2:0] == 3'd6);
    wire        gemm_cmd_done;
    wire [31:0] gemm_cmd_out;

    npu_gemm_v1 #(
        .A_CAP_BYTES(65536)
    ) u_gemm (
        .clk          (clk),
        .rst_n        (rst_n),
        .cmd_valid    (gemm_cmd_valid),
        .cmd_funct7   (funct7_i[6:0]),
        .cmd_rs1      (rs1_i),
        .cmd_rs2      (rs2_i),
        .cmd_done     (gemm_cmd_done),
        .cmd_out      (gemm_cmd_out),
        .cmo_req_o    (npu_cmo_req),
        .cmo_op_o     (npu_cmo_op),
        .cmo_addr_o   (npu_cmo_addr),
        .cmo_done_i   (npu_cmo_done),
        .M_AXI_AWADDR (M_AXI_AWADDR),
        .M_AXI_AWLEN  (M_AXI_AWLEN),
        .M_AXI_AWSIZE (M_AXI_AWSIZE),
        .M_AXI_AWBURST(M_AXI_AWBURST),
        .M_AXI_AWLOCK (M_AXI_AWLOCK),
        .M_AXI_AWCACHE(M_AXI_AWCACHE),
        .M_AXI_AWPROT (M_AXI_AWPROT),
        .M_AXI_AWQOS  (M_AXI_AWQOS),
        .M_AXI_AWUSER (M_AXI_AWUSER),
        .M_AXI_AWVALID(M_AXI_AWVALID),
        .M_AXI_AWREADY(M_AXI_AWREADY),
        .M_AXI_WDATA  (M_AXI_WDATA),
        .M_AXI_WSTRB  (M_AXI_WSTRB),
        .M_AXI_WLAST  (M_AXI_WLAST),
        .M_AXI_WVALID (M_AXI_WVALID),
        .M_AXI_WREADY (M_AXI_WREADY),
        .M_AXI_BRESP  (M_AXI_BRESP),
        .M_AXI_BVALID (M_AXI_BVALID),
        .M_AXI_BREADY (M_AXI_BREADY),
        .M_AXI_ARADDR (M_AXI_ARADDR),
        .M_AXI_ARLEN  (M_AXI_ARLEN),
        .M_AXI_ARSIZE (M_AXI_ARSIZE),
        .M_AXI_ARBURST(M_AXI_ARBURST),
        .M_AXI_ARLOCK (M_AXI_ARLOCK),
        .M_AXI_ARCACHE(M_AXI_ARCACHE),
        .M_AXI_ARPROT (M_AXI_ARPROT),
        .M_AXI_ARQOS  (M_AXI_ARQOS),
        .M_AXI_ARUSER (M_AXI_ARUSER),
        .M_AXI_ARVALID(M_AXI_ARVALID),
        .M_AXI_ARREADY(M_AXI_ARREADY),
        .M_AXI_RDATA  (M_AXI_RDATA),
        .M_AXI_RRESP  (M_AXI_RRESP),
        .M_AXI_RLAST  (M_AXI_RLAST),
        .M_AXI_RVALID (M_AXI_RVALID),
        .M_AXI_RREADY (M_AXI_RREADY)
    );

    wire        vec_cmd_valid = (top_st == S_IDLE) && NPU_start && (funct3_i[2:0] == 3'd7);
    wire        vec_cmd_done;
    wire [31:0] vec_cmd_out;

    npu_vec u_vec (
        .clk        (clk),
        .rst_n      (rst_n),
        .cmd_valid  (vec_cmd_valid),
        .cmd_funct7 (funct7_i[6:0]),
        .cmd_rs1    (rs1_i),
        .cmd_rs2    (rs2_i),
        .cmd_done   (vec_cmd_done),
        .cmd_out    (vec_cmd_out)
    );

    // CFU response mux (funct3==6 -> u_gemm, 7 -> u_vec, 0 -> scalar add, others -> 0)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            top_st     <= S_IDLE;
            NPU_done   <= 1'b0;
            NPU_out    <= 32'd0;
            scalar_res <= 32'd0;
        end else begin
            NPU_done <= 1'b0;
            case (top_st)
                S_IDLE: begin
                    if (NPU_start) begin
                        if (funct3_i[2:0] == 3'd6) begin
                            if (gemm_cmd_done) begin
                                NPU_out  <= gemm_cmd_out;
                                NPU_done <= 1'b1;
                            end else begin
                                top_st <= S_WAIT_GEMM;
                            end
                        end else if (funct3_i[2:0] == 3'd7) begin
                            top_st <= S_WAIT_VEC;
                        end else if (funct3_i[2:0] == 3'd0) begin
                            scalar_res <= rs1_i + rs2_i + funct7_i;
                            top_st     <= S_SCALAR;
                        end else begin
                            NPU_out  <= 32'd0;
                            NPU_done <= 1'b1;
                        end
                    end
                end

                S_WAIT_GEMM: begin
                    if (gemm_cmd_done) begin
                        NPU_out  <= gemm_cmd_out;
                        NPU_done <= 1'b1;
                        top_st   <= S_IDLE;
                    end
                end

                S_WAIT_VEC: begin
                    if (vec_cmd_done) begin
                        NPU_out  <= vec_cmd_out;
                        NPU_done <= 1'b1;
                        top_st   <= S_IDLE;
                    end
                end

                S_SCALAR: begin
                    NPU_out  <= scalar_res;
                    NPU_done <= 1'b1;
                    top_st   <= S_IDLE;
                end

                default: top_st <= S_IDLE;
            endcase
        end
    end
endmodule
