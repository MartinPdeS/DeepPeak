// Fixed-width ADC-to-waveform core and optional strict-maximum readout.
module deeppeak_peaks #(
    parameter logic [15:0] MIN_HEIGHT = 16'd819
)(
    input wire clk, rst, in_valid,
    input wire signed [15:0] adc,
    output wire out_valid,
    output wire [31:0] sample_index,
    output wire signed [15:0] waveform,
    output wire peak_valid,
    output wire [31:0] peak_index,
    output wire signed [15:0] offset_q12,
    output wire [15:0] height
);
    deeppeak core(.*);
    peak_interpolator #(.MIN_HEIGHT(MIN_HEIGHT)) readout(
        .clk(clk), .rst(rst), .in_valid(out_valid), .waveform(waveform),
        .sample_index(sample_index), .peak_valid(peak_valid),
        .peak_index(peak_index), .offset_q12(offset_q12), .height(height)
    );
endmodule
