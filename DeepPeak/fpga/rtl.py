"""Generate explicit register-balanced arithmetic with no DSP vendor primitives."""

from pathlib import Path
import json
from shutil import copyfile
import numpy as np


def _literal(*, value, bits=16):
    """Emit a sized two's complement constant."""
    return f"{bits}'sh{int(value) % (1 << bits):0{bits // 4}x}"


def export(*, pipeline, directory):
    """Write a complete build directory for one frozen pipeline configuration."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    latency = pipeline.latency
    lines = [
        f"""// DeepPeak generated core. All delays count rising edges, including invalid ticks.
module deeppeak(
    input wire clk, rst, in_valid,
    input wire signed [15:0] adc,
    output reg out_valid, peak,
    output reg [31:0] sample_index,
    output reg signed [15:0] logit, height, offset, width, error,
    output reg [15:0] score
);
localparam integer LATENCY = {latency};
reg [LATENCY-1:0] v;
reg [31:0] tick;
always @(posedge clk) begin
    if (rst) begin
        v <= 0;
        tick <= 0;
    end else begin
        v <= {{v[LATENCY-2:0], in_valid}};
        tick <= tick + 1;
    end
end
function automatic signed [15:0] saturate;
    input signed [31:0] sum;
    input rectify;
    begin
        if (rectify && sum < 0) saturate = 0;
        else if (sum > 2097151) saturate = 16'sh7fff;
        else if (sum < -2097152) saturate = 16'sh8000;
        else saturate = sum[21:6];
    end
endfunction
"""
    ]
    inputs = ["adc"]
    delay = 0
    for stage, layer in enumerate(pipeline.layers):
        valid = "in_valid" if not delay else f"v[{delay - 1}]"
        padding = _literal(value=pipeline.baseline if not stage else 0)
        prefix = f"s{stage}"
        taps = len(layer.weights)
        history = (taps - 1) * layer.spacing
        lines.append(f"// Stage {stage}: {taps} taps, dilation {layer.spacing}, delay {layer.cycles}.")
        for channel, name in enumerate(inputs):
            base = f"{prefix}_x{channel}"
            lines.append(f"wire signed [15:0] {base}_0 = {valid} ? {name} : {padding};")
            for age in range(1, history + 1):
                lines.append(f"reg signed [15:0] {base}_{age};")
                lines.append(f"always @(posedge clk) {base}_{age} <= rst ? {padding} : {base}_{age - 1};")
        inputs = []
        for channel, bias in enumerate(layer.bias):
            label = f"{prefix}_y{channel}"
            terms = [_literal(value=int(bias) + 32, bits=32)]
            for tap, source in zip(*np.nonzero(layer.weights[:, :, channel])):
                age = (taps - 1 - tap) * layer.spacing
                weight = _literal(value=layer.weights[tap, source, channel], bits=8)
                product = f"{label}_p{len(terms)}"
                lines.append(f"reg signed [31:0] {product};")
                lines.append(f"always @(posedge clk) {product} <= {prefix}_x{source}_{age} * {weight};")
                terms.append(product)
            for level in range(layer.fan_in.bit_length()):
                reduced = []
                for i in range(0, len(terms), 2):
                    name = f"{label}_a{level}_{i // 2}"
                    expression = " + ".join(terms[i : i + 2])
                    lines.append(f"reg signed [31:0] {name};")
                    lines.append(f"always @(posedge clk) {name} <= {expression};")
                    reduced.append(name)
                terms = reduced
            lines.append(f"reg signed [15:0] {label};")
            lines.append(f"always @(posedge clk) {label} <= saturate({terms[0]}, 1'b{int(layer.rectified[channel])});")
            inputs.append(label)
        delay += layer.cycles
    radius = pipeline.spacing
    # Invalid neighbors rank below even the minimum valid signed score.
    lines.append(f"wire signed [16:0] rank_0 = v[{delay - 1}] ? {{ {inputs[0]}[15], {inputs[0]} }} : 17'sh10000;")
    for age in range(1, 2 * radius + 1):
        lines.append(f"reg signed [16:0] rank_{age};")
        lines.append(f"always @(posedge clk) rank_{age} <= rst ? 17'sh10000 : rank_{age - 1};")
    for field, name in enumerate(inputs[1:]):
        for age in range(radius):
            source = name if age == 0 else f"field{field}_{age - 1}"
            lines.append(f"reg signed [15:0] field{field}_{age};")
            lines.append(f"always @(posedge clk) field{field}_{age} <= {source};")
    current = f"rank_{radius}"
    tests = [f"({current} {'>' if i > radius else '>='} rank_{i})" for i in range(2 * radius + 1) if i != radius]
    lines.append(f"""always @(posedge clk) begin
    out_valid <= !rst && v[LATENCY-1];
    peak <= !rst && v[LATENCY-1] && ($signed({current}[15:0]) >= {_literal(value=pipeline.threshold)}) &&
        {" && ".join(tests)};
    sample_index <= tick - LATENCY;
    logit <= {current}[15:0];
    height <= field0_{radius - 1} < 0 ? 0 : field0_{radius - 1};
    offset <= field1_{radius - 1} > 4096 ? 16'sd4096 : field1_{radius - 1} < -4096 ? -16'sd4096 : field1_{radius - 1};
    width <= field2_{radius - 1} < 0 ? 0 : field2_{radius - 1};
    error <= field3_{radius - 1} < 0 ? 0 : field3_{radius - 1};
    case ({current}[15:8])""")
    for index, value in enumerate(pipeline.score_lut):
        lines.append(f"        8'h{index ^ 128:02x}: score <= 16'd{value};")
    lines.extend(["    endcase", "end", "endmodule", ""])
    (directory / "deeppeak.sv").write_text("\n".join(lines))
    (directory / "clock.xdc").write_text("create_clock -name adc_clock -period 8.000 [get_ports clk]\n")
    (directory / "config.json").write_text(
        json.dumps(dict(model=pipeline.model, weights=pipeline.weights_path.name, weights_sha256=pipeline.weights_sha256, parameter_count=pipeline.parameter_count, baseline=pipeline.baseline, spacing=radius, threshold=pipeline.threshold, **pipeline.resources), indent=2) + "\n"
    )
    rng = np.random.default_rng(451)
    with (directory / "vectors.txt").open("w") as stream:
        for case in (-1, 0, 1, 2):
            adc = rng.integers(-32768, 32768, 1024)
            valid = np.ones(len(adc), bool)
            if case == 0:
                x = np.arange(len(adc))
                signal = np.exp(-0.5 * ((x - 320) / (5 * radius)) ** 2) + 0.7 * np.exp(-0.5 * ((x - 333 - 10 * radius) / (5 * radius)) ** 2)
                adc = np.clip(np.rint(pipeline.baseline + 4096 * signal), -32768, 32767).astype(int)
            elif case in (-1, 1):
                valid = rng.random(len(adc)) > 0.2
            else:
                adc[::2] = 32767
                adc[1::2] = -32768
            expected = pipeline.run(adc=adc, valid=valid)
            stream.write("1 0 0 0 0 0\n")
            for cycle, (sample, present) in enumerate(zip(np.pad(adc, (0, latency)), np.pad(valid, (0, latency)))):
                if case == -1 and cycle == 300:
                    break
                word = int(expected["index"][cycle])
                for field in ("logit", "score", "height", "offset", "width", "error"):
                    word = (word << 16) | (int(expected[field][cycle]) & 65535)
                stream.write(f"0 {int(present)} {int(sample) & 65535:04x} {int(expected['valid'][cycle])} {int(expected['event'][cycle])} {word:032x}\n")
    (directory / "tb.sv").write_text("""module tb;
    logic clk=0, rst, in_valid;
    logic signed [15:0] adc;
    wire out_valid, peak;
    wire [31:0] sample_index;
    wire signed [15:0] logit, height, offset, width, error;
    wire [15:0] score;
    logic expected_valid, expected_peak;
    logic [127:0] expected;
    integer file, count=0;
    deeppeak dut(.*);
    initial begin
        file=$fopen("vectors.txt","r");
        if (file == 0) $fatal(1,"Missing vector file");
        while ($fscanf(file,"%h %h %h %h %h %h",rst,in_valid,adc,expected_valid,expected_peak,expected)==6) begin
            #1; clk=1; #1;
            if (out_valid !== expected_valid || peak !== expected_peak ||
                (expected_valid && {sample_index,logit,score,height,offset,width,error} !== expected))
                $fatal(1,"Mismatch at clock %0d, expected %h, got %h",count,expected,{sample_index,logit,score,height,offset,width,error});
            clk=0;
            count=count+1;
        end
        if (count != 301+3*(1025+dut.LATENCY)) $fatal(1,"Incomplete vectors");
        $display("PASS %0d clocks",count);
        $finish;
    end
endmodule
""")
    for name in ("event_fifo.sv", "tb_fifo.sv"):
        copyfile(Path(__file__).with_name(name), directory / name)
    copyfile(directory / "clock.xdc", directory / "clock.sdc")
    return directory
