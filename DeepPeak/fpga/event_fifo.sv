// Optional synchronous queue. Discard newest on overflow, never stall the ADC.
// Connect push to peak and payload to {sample_index,logit,score,height,offset,width,error}.
module deeppeak_event_fifo(
    input wire clk, rst, push, ready,
    input wire [127:0] payload,
    output wire valid,
    output wire [127:0] data,
    output reg overflow
);
    reg [127:0] memory [0:15];
    reg [4:0] head, tail;
    assign valid = head != tail;
    assign data = memory[head[3:0]];
    wire full = (head ^ tail) == 5'd16;
    wire pop = ready && valid;
    always @(posedge clk) begin
        if (rst) begin
            head <= 0;
            tail <= 0;
            overflow <= 0;
        end else begin
            if (pop) head <= head + 1'b1;
            if (push && (!full || pop)) begin
                memory[tail[3:0]] <= payload;
                tail <= tail + 1'b1;
            end else if (push) overflow <= 1;
        end
    end
endmodule
