// Optional parabolic readout. Accept one nonnegative waveform code per tick.
// Strict local maxima only. Input index and valid travel with the center.
module peak_interpolator #(
    parameter logic [15:0] MIN_HEIGHT = 16'd819
)(
    input wire clk, rst, in_valid,
    input wire [15:0] waveform,
    input wire [31:0] sample_index,
    output logic peak_valid,
    output logic [31:0] peak_index,
    output logic signed [15:0] offset_q12,
    output logic [15:0] height
);
    logic [15:0] left, center;
    logic [31:0] center_index;
    logic left_valid, center_valid;
    logic [12:0] valid, negative;
    logic [31:0] idx [0:12];
    logic [15:0] amp [0:12], difference [0:12];
    logic [16:0] denominator [0:12], remainder [0:12];
    logic [11:0] quotient [0:12];
    wire [15:0] delta = waveform > left ? waveform-left : left-waveform;
    wire [27:0] gain = difference[12] * quotient[12];
    wire [15:0] shift = ({4'd0,quotient[12]} + 16'd1) >> 1;
    always @(posedge clk) begin
        left <= center;
        center <= waveform;
        center_index <= sample_index;
        left_valid <= !rst && center_valid;
        center_valid <= !rst && in_valid;
        valid[0] <= !rst && left_valid && center_valid && in_valid &&
                    center >= MIN_HEIGHT && center > left && center > waveform;
        negative[0] <= waveform < left;
        idx[0] <= center_index;
        amp[0] <= center;
        difference[0] <= delta;
        denominator[0] <= {center,1'b0} - {1'b0,left} - {1'b0,waveform};
        remainder[0] <= {1'b0,delta};
        quotient[0] <= 0;
        peak_valid <= !rst && valid[12];
        peak_index <= idx[12];
        offset_q12 <= negative[12] ? -$signed(shift) : $signed(shift);
        height <= amp[12] + {3'd0,gain[27:15]} + {15'd0,gain[14]};
    end
    // Restoring division with one quotient bit per registered stage.
    for (genvar i=0; i<12; i=i+1) begin: divide
        wire [17:0] twice = {remainder[i],1'b0};
        wire take = twice >= {1'b0,denominator[i]};
        wire [17:0] reduced = take ? twice - {1'b0,denominator[i]} : twice;
        always @(posedge clk) begin
            valid[i+1] <= !rst && valid[i];
            negative[i+1] <= negative[i];
            idx[i+1] <= idx[i];
            amp[i+1] <= amp[i];
            difference[i+1] <= difference[i];
            denominator[i+1] <= denominator[i];
            remainder[i+1] <= reduced[16:0];
            quotient[i+1] <= {quotient[i][10:0],take};
        end
    end
endmodule
