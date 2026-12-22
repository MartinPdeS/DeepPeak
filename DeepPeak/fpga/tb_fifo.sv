module tb_fifo;
    logic clk=0, rst=1, push=0, ready=0;
    logic [127:0] payload;
    wire valid, overflow;
    wire [127:0] data;
    deeppeak_event_fifo dut(.*);
    task automatic tick;
        #1; clk=1; #1; clk=0;
    endtask
    initial begin
        tick();
        rst=0;
        push=1;
        for (int i=0; i<16; i++) begin
            payload=128'(i);
            tick();
        end
        if (!valid || overflow || data!==0) $fatal(1,"Fill");
        ready=1;
        payload=16;
        tick();
        if (overflow) $fatal(1,"Concurrent pop and push");
        ready=0;
        payload=17;
        tick();
        push=0;
        ready=1;
        for (int i=1; i<=16; i++) begin
            if (!valid || !overflow || data!==128'(i)) $fatal(1,"Order");
            tick();
        end
        if (valid || !overflow) $fatal(1,"Drain");
        rst=1;
        tick();
        if (valid || overflow) $fatal(1,"Reset");
        $display("PASS FIFO");
        $finish;
    end
endmodule
