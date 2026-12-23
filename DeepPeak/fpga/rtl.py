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
    waveform = pipeline.model != "unrolled"
    heads = pipeline.heads
    extra = "".join(", " + name for name in heads[1:])
    ports = (
        f"""    output reg out_valid,
    output reg [31:0] sample_index,
    output reg signed [15:0] waveform{extra}"""
        if waveform
        else """    output reg out_valid, peak,
    output reg [31:0] sample_index,
    output reg signed [15:0] logit, height, offset, width, error,
    output reg [15:0] score"""
    )
    lines = [
        f"""// DeepPeak generated core. All delays count rising edges, including invalid ticks.
module deeppeak(
    input wire clk, rst, in_valid,
    input wire signed [15:0] adc,
{ports}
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
    configurable = {}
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
        products = {}
        for channel, bias in enumerate(layer.bias):
            label = f"{prefix}_y{channel}"
            terms = [_literal(value=int(bias) + 32, bits=32)]
            for tap, source in zip(*np.nonzero(layer.weights[:, :, channel])):
                age = (taps - 1 - tap) * layer.spacing
                weight = _literal(value=layer.weights[tap, source, channel], bits=8)
                key = (source, age, weight)
                if key in products:
                    terms.append(products[key])
                    continue
                product = f"{label}_p{len(terms)}"
                products[key] = product
                lines.append(f"reg signed [31:0] {product};")
                lines.append(f"always @(posedge clk) {product} <= {prefix}_x{source}_{age} * {weight};")
                terms.append(product)
            for level in range(layer.fan_in.bit_length()):
                reduced = []
                for i in range(0, len(terms), 2):
                    name = f"{label}_a{level}_{i // 2}"
                    expression = " + ".join(terms[i : i + 2])
                    lines.append(f"reg signed [31:0] {name};")
                    if pipeline.slopes and level == 0 and i == 0:
                        slope = int(pipeline.slopes[stage][channel])
                        base = int(bias) + 32 - int(np.floor(slope * (pipeline.sigma - 5) + 0.5))
                        offset = _literal(value=base, bits=32)
                        gradient = _literal(value=slope, bits=32)
                        dynamic = f"{offset} + (($signed(cfg) * {gradient} + 32'sd128) >>> 8)"
                        configurable[len(lines)] = f"always @(posedge clk) {name} <= {dynamic}{expression[len(terms[0]) :]};"
                    lines.append(f"always @(posedge clk) {name} <= {expression};")
                    reduced.append(name)
                terms = reduced
            lines.append(f"reg signed [15:0] {label};")
            lines.append(f"always @(posedge clk) {label} <= saturate({terms[0]}, 1'b{int(layer.rectified[channel])});")
            inputs.append(label)
        delay += layer.cycles
    if waveform:
        lines.append(f"""always @(posedge clk) begin
    out_valid <= !rst && v[LATENCY-1];
    sample_index <= tick - LATENCY;
    {" ".join(f"{head} <= {value};" for head, value in zip(heads, inputs))}
end
endmodule
""")
    else:
        _event_output(pipeline=pipeline, lines=lines, inputs=inputs, delay=delay)
    if waveform:
        # Continuous AXI4-Stream subset with no backpressure. Configuration
        # is captured on reset, before accepting any ADC words.
        config = "input wire signed [9:0] width_delta_q8," if pipeline.slopes else ""
        register = "reg signed [9:0] cfg; always @(posedge aclk) if (!aresetn) cfg <= width_delta_q8;" if pipeline.slopes else ""
        ports_axis = f"""module deeppeak_axis(
    {config}
    input wire aclk, aresetn, s_axis_tvalid,
    input wire signed [15:0] s_axis_tdata,
    output wire m_axis_tvalid,
    output logic signed [15:0] m_axis_tdata{extra},
    output reg [31:0] sample_index
);
wire clk=aclk, rst=!aresetn, in_valid=s_axis_tvalid;
wire signed [15:0] adc=s_axis_tdata;
reg out_valid;
reg signed [15:0] waveform;
assign m_axis_tvalid=out_valid;
assign m_axis_tdata=waveform;
{register}
"""
        axis_lines = lines.copy()
        axis_lines[0] = ports_axis + lines[0][lines[0].index("localparam integer LATENCY") :]
        for index, replacement in configurable.items():
            axis_lines[index] = replacement
        (directory / "deeppeak_axis.sv").write_text("\n".join(axis_lines))
        (directory / "axis.xdc").write_text(f"create_clock -name adc_clock -period {1e9 / pipeline.clock_frequency:.3f} [get_ports aclk]\n")
    (directory / "deeppeak.sv").write_text("\n".join(lines))
    (directory / "clock.xdc").write_text(f"create_clock -name adc_clock -period {1e9 / pipeline.clock_frequency:.3f} [get_ports clk]\n")
    (directory / "config.json").write_text(json.dumps(dict(weights=pipeline.weights_path.name, weights_sha256=pipeline.weights_sha256, parameter_count=pipeline.parameter_count, baseline=pipeline.baseline, spacing=pipeline.spacing, threshold=pipeline.threshold, **pipeline.report()), indent=2) + "\n")
    radius = pipeline.spacing or 1
    fields = heads if waveform else ("logit", "score", "height", "offset", "width", "error")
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
                for field in fields:
                    word = (word << 16) | (int(expected[field][cycle]) & 65535)
                peak = 0 if waveform else int(expected["event"][cycle])
                stream.write(f"0 {int(present)} {int(sample) & 65535:04x} {int(expected['valid'][cycle])} {peak} {word:032x}\n")
    signals = (
        """    wire out_valid;
    wire peak = 0;
    wire signed [15:0] waveform%s;
    wire [127:0] actual = {%ssample_index,waveform%s};"""
        % (extra, f"{96 - 16 * len(heads)}'b0," if len(heads) < 6 else "", extra)
        if waveform
        else """    wire out_valid, peak;
    wire signed [15:0] logit, height, offset, width, error;
    wire [15:0] score;
    wire [127:0] actual = {sample_index,logit,score,height,offset,width,error};"""
    )
    (directory / "tb.sv").write_text(f"""module tb;
    logic clk=0, rst, in_valid;
    logic signed [15:0] adc;
    wire [31:0] sample_index;
{signals}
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
                (expected_valid && actual !== expected))
                $fatal(1,"Mismatch at clock %0d, expected %h, got %h",count,expected,actual);
            clk=0;
            count=count+1;
        end
        if (count != 301+3*(1025+dut.LATENCY)) $fatal(1,"Incomplete vectors");
        $display("PASS %0d clocks",count);
        $finish;
    end
endmodule
""")
    if waveform:
        from . import interpolate

        for name in ("peak_interpolator.sv", "tb_interpolator.sv", "deeppeak_peaks.sv"):
            copyfile(Path(__file__).with_name(name), directory / name)
        if extra:
            chain = directory / "deeppeak_peaks.sv"
            # The interpolator reports the center sample fourteen cycles
            # after capture. Match that delay including the capture register.
            wiring = f"""wire signed [15:0] {", ".join(heads[1:])};
    deeppeak core(.*);
    reg [15:0] heights [0:14];
    always @(posedge clk) begin
        heights[0] <= amplitude;
        for (integer i=1; i<=14; i=i+1)
            heights[i] <= heights[i-1];
    end
    assign height = heights[14];"""
            chain.write_text(chain.read_text().replace("deeppeak core(.*);", wiring).replace(".height(height)", ".height()"))
        for filename in ("interpolation.txt", "chain.txt"):
            with (directory / filename).open("w") as stream:
                for _ in range(2):
                    codes = rng.integers(0, 32768, 1024)
                    present = rng.random(1024) > 0.12
                    if filename == "chain.txt":
                        codes -= 16384
                        expected = pipeline.run_peaks(adc=codes, valid=present)
                    else:
                        codes[:12] = [0, 32767, 32766, 0, 819, 0, 0, 820, 820, 0, 819, 3]
                        present[:12] = True
                        expected = interpolate(waveform=codes, valid=present)
                    stream.write("1 0 0 0 0 0 0 0\n")
                    for tick in range(len(expected["valid"])):
                        values = [0, int(tick < len(codes) and present[tick]), int(codes[tick]) & 0xFFFF if tick < len(codes) else 0, tick]
                        values.extend(int(expected[k][tick]) for k in ("valid", "index", "offset_q12", "height"))
                        values[6] &= 65535
                        stream.write(" ".join(f"{word:x}" for word in values) + "\n")
        cfg_port = ""
        if pipeline.slopes:
            word = _literal(value=round((pipeline.sigma - 5) * 256), bits=10)
            cfg_port = f".width_delta_q8({word}),"
        connections = "".join(f".{name}({name})," for name in heads[1:])
        instance = f"""deeppeak_axis dut({connections}{cfg_port}.aclk(clk),.aresetn(!rst),.s_axis_tvalid(in_valid),
        .s_axis_tdata(adc),.m_axis_tvalid(out_valid),.m_axis_tdata(waveform),.sample_index(sample_index));"""
        test = (directory / "tb.sv").read_text().replace("module tb;", "module tb_axis;").replace("deeppeak dut(.*);", instance)
        (directory / "tb_axis.sv").write_text(test)
    else:
        for name in ("event_fifo.sv", "tb_fifo.sv"):
            copyfile(Path(__file__).with_name(name), directory / name)
    copyfile(directory / "clock.xdc", directory / "clock.sdc")
    return directory


def _event_output(*, pipeline, lines, inputs, delay):
    """Emit the registered local maximum detector and event fields."""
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
