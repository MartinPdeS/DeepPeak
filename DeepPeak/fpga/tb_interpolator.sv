module tb_interpolator;
    logic clk=0, rst, in_valid;
    logic [15:0] waveform;
    logic [31:0] sample_index;
    wire peak_valid;
    wire [31:0] peak_index;
    wire signed [15:0] offset_q12;
    wire [15:0] height;
    logic expected;
    logic [31:0] index_word;
    logic [15:0] offset_word, height_word;
    integer file, count=0;
`ifdef CHAIN
    deeppeak_peaks dut(.clk(clk),.rst(rst),.in_valid(in_valid),.adc(waveform),
        .out_valid(),.sample_index(),.waveform(),.peak_valid(peak_valid),
        .peak_index(peak_index),.offset_q12(offset_q12),.height(height));
    wire [31:0] LINES=2*(1025+dut.core.LATENCY+15);
    localparam string VECTORS="chain.txt";
`else
    peak_interpolator dut(.*);
    localparam integer LINES=2078;
    localparam string VECTORS="interpolation.txt";
`endif
    initial begin
        file=$fopen(VECTORS,"r");
        if (file == 0) $fatal(1,"Missing vector file");
        while ($fscanf(file,"%h %h %h %h %h %h %h %h",rst,in_valid,waveform,sample_index,expected,index_word,offset_word,height_word)==8) begin
            #1; clk=1; #1;
            if (peak_valid !== expected || (expected && {peak_index,offset_q12,height} !== {index_word,offset_word,height_word}))
                $fatal(1,"Interpolation mismatch at %0d",count);
            clk=0;
            count=count+1;
        end
        if(count != LINES) $fatal(1,"Truncated interpolation vectors");
        $display("PASS %0d clocks",count);
        $finish;
    end
endmodule
