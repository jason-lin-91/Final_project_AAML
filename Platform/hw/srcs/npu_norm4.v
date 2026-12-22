`timescale 1ns / 1ps
// CPU loads exact signed TFLM input contributions once per chain.
// Each byte passes independently through one pipelined double-round unit.
module npu_norm4 (
    input wire clk, rst_n, valid,
    input wire [6:0] op,
    input wire [31:0] lhs, rhs,
    output reg done,
    output reg [31:0] result
);
    reg [1:0] mode;
    reg [7:0] slot;
    reg [31:0] mul [0:3];
    reg [31:0] params [0:3]; // {zero_b,zero_a,output_zero,shift}
    reg [31:0] x, y;
    reg [2:0] remaining;
    reg [1:0] returned;
    wire issue = (remaining != 0);
    wire [31:0] param = params[mode];

    // Signed ordered tables use (int8 + 128), i.e. invert the sign bit.
    (* ram_style="block" *) reg [31:0] ta [0:1023];
    (* ram_style="block" *) reg [31:0] tb [0:1023];
    reg signed [31:0] aa, bb;
    always @(posedge clk) begin
        if (valid && op == 7'd3) begin
            ta[{mode,slot}] <= lhs;
            tb[{mode,slot}] <= rhs;
        end
        aa <= ta[{mode,~x[7],x[6:0]}];
        bb <= tb[{mode,~y[7],y[6:0]}];
    end

    reg signed [8:0] ax, by;
    reg signed [31:0] acc;
    reg v1, v2;
    wire signed [17:0] product = ax * by;
    always @(posedge clk) begin
        ax <= $signed({x[7],x[7:0]}) - $signed({param[23],param[23:16]});
        by <= $signed({y[7],y[7:0]}) - $signed({param[31],param[31:24]});
        acc <= (mode == 1) ? {{14{product[17]}},product} : aa + bb;
    end
    wire qvalid;
    wire signed [7:0] q;
    npu_requant quant (
        .clk(clk), .rst_n(rst_n), .in_valid(v2), .in_acc(acc),
        .in_mul(mul[mode]), .in_shift({{24{param[7]}},param[7:0]}),
        .in_out_off({{24{param[15]}},param[15:8]}),
        .in_act_min(-16'sd128), .in_act_max(16'sd127),
        .out_valid(qvalid), .out_q(q)
    );

    always @(posedge clk) begin
        if (valid && op == 7'd1) mul[lhs[1:0]] <= rhs;
        if (valid && op == 7'd2) params[mode] <= lhs;
    end

    // Row statistics use post-requantization bytes. Op 7 starts a fresh
    // row; 128 calls to op 12 return the same words as op 8 and save them
    // here. Both row sums fit in 17 signed bits [-65536, 65024].
    (* ram_style="block" *) reg [7:0] row_mem [0:511];
    reg capture;
    reg [8:0] row_ptr;
    reg signed [16:0] row_sum;

    // The CPU selects a precomputed table after rounding the mean. Each
    // of 16 slots holds 32 little-endian words of eight signed entries.
    (* ram_style="block" *) reg [63:0] squares [0:511];
    reg [8:0] table_wr;
    reg [3:0] table_sel;
    reg [9:0] scan; // 0..511 issue a read; 512 is idle
    reg [2:0] scan_valid;
    reg [7:0] row_q;
    reg [63:0] table_word;
    reg [2:0] lane;
    reg signed [7:0] square_q;
    reg signed [16:0] square_sum;
    wire signed [16:0] square_next = square_sum + square_q;

    // Three stages before accumulation: row BRAM, table BRAM, byte mux.
    // Slot data is managed by software. Never reset the RAM contents.
    always @(posedge clk) begin
        if (capture && qvalid) row_mem[row_ptr] <= q;
        if (!scan[9]) row_q <= row_mem[scan[8:0]];
        if (valid && op == 7'd6) squares[table_wr] <= {rhs,lhs};
        if (scan_valid[0]) begin
            table_word <= squares[{table_sel,~row_q[7],row_q[6:3]}];
            lane <= row_q[2:0];
        end
        if (scan_valid[1]) square_q <= table_word[{lane,3'b000} +: 8];
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done <= 0;
            result <= 0;
            mode <= 0;
            slot <= 0;
            remaining <= 0;
            returned <= 0;
            x <= 0;
            y <= 0;
            v1 <= 0;
            v2 <= 0;
            capture <= 0;
            row_ptr <= 0;
            row_sum <= 0;
            table_wr <= 0;
            table_sel <= 0;
            scan <= 10'd512;
            scan_valid <= 0;
            square_sum <= 0;
        end else begin
            done <= 0;
            v1 <= issue;
            v2 <= v1;
            if (!scan[9]) scan <= scan + 1'b1;
            scan_valid <= {scan_valid[1:0],!scan[9]};
            if (scan_valid[2]) begin
                square_sum <= square_next;
                if (!scan_valid[1]) begin
                    result <= {{15{square_next[16]}},square_next};
                    done <= 1;
                end
            end
            if (valid) begin
                result <= 0;
                done <= 1;
                case (op)
                    0: result <= 32'h4e340001;
                    1: begin mode <= lhs[1:0]; slot <= 0; end
                    2: result <= 0;
                    3: slot <= slot + 1'b1;
                    4: result <= 32'h53513601;
                    5: table_wr <= {lhs[3:0],5'b0};
                    6: table_wr[4:0] <= table_wr[4:0] + 1'b1;
                    7: begin row_ptr <= 0; row_sum <= 0; end
                    8,9,10,11,12: begin
                        capture <= (op == 7'd12);
                        mode <= op[1:0];
                        done <= 0;
                        x <= lhs;
                        y <= rhs;
                        remaining <= 4;
                        returned <= 0;
                    end
                    13: result <= {{15{row_sum[16]}},row_sum};
                    14: begin
                        table_sel <= lhs[3:0];
                        square_sum <= 0;
                        scan <= 0;
                        done <= 0;
                    end
                    default: result <= 32'hffffffff;
                endcase
            end else if (issue) begin
                x <= x >> 8;
                y <= y >> 8;
                remaining <= remaining - 1'b1;
            end
            if (qvalid) begin
                if (capture) begin
                    row_sum <= row_sum + q;
                    row_ptr <= row_ptr + 1'b1;
                end
                result <= {q, result[31:8]};
                returned <= returned + 1'b1;
                done <= (returned == 3);
            end
        end
    end
endmodule
