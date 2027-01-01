import os, tempfile, unittest
from processor import (BoundedBuffer, Event, PartitionedProcessor,
                       StreamProcessor, synthetic_stream)
class T(unittest.TestCase):
    def test_dedup_late_dlq(self):
        p=StreamProcessor(window_seconds=60,allowed_lateness=10)
        self.assertEqual(p.process(Event("a","k",0,5.0)),"applied")
        self.assertEqual(p.process(Event("a","k",0,5.0)),"duplicate")
        p.process(Event("b","k",200,1.0))  # watermark 190
        self.assertEqual(p.process(Event("c","k",30,9.0)),"late")
        self.assertEqual(len(p.dlq),1)
        self.assertEqual(p.windows[("k",0)]["sum"],5.0)
    def test_checkpoint_restore_replay_exactly_once(self):
        events=synthetic_stream(4000)
        p=StreamProcessor(); p.process_many(events[:2000])
        p=StreamProcessor.restore(p.checkpoint()); p.process_many(events[2000:])
        before={k:dict(v) for k,v in p.windows.items()}
        p.process_many(events[:500])  # replay
        self.assertEqual(before,p.windows)
    def test_invalid_to_dlq(self):
        p=StreamProcessor(); self.assertEqual(p.process(Event("","k",0,1.0)),"invalid")
    def test_same_key_same_partition_keys_spread(self):
        pp=PartitionedProcessor(n_partitions=4)
        keys=["saskatoon","regina","winnipeg","calgary","edmonton","thompson"]
        self.assertEqual(pp.partition_for("saskatoon"),pp.partition_for("saskatoon"))
        self.assertGreater(len({pp.partition_for(k) for k in keys}),1)
    def test_partition_watermarks_are_independent(self):
        pp=PartitionedProcessor(n_partitions=4,allowed_lateness=10)
        keys=["saskatoon","regina","winnipeg","calgary","edmonton","thompson",
              "moose-jaw","brandon"]
        a=keys[0]
        b=next(k for k in keys if pp.partition_for(k)!=pp.partition_for(a))
        pp.process(Event("1",a,10000,1.0))       # pushes only a's partition ahead
        # An old event for b is still on time in b's partition.
        self.assertEqual(pp.process(Event("2",b,0,2.0)),"applied")
        self.assertEqual(pp.process(Event("3",a,0,2.0)),"late")
    def test_bounded_buffer_backpressure(self):
        buf=BoundedBuffer(capacity=3)
        results=[buf.offer(Event(str(i),"k",i,1.0)) for i in range(5)]
        self.assertEqual(results,[True,True,True,False,False])
        self.assertEqual(buf.rejected,2); self.assertEqual(buf.high_water,3)
        self.assertTrue(buf.full)
        drained=buf.drain(2)
        self.assertEqual([e.event_id for e in drained],["0","1"])  # FIFO
        self.assertTrue(buf.offer(Event("5","k",5,1.0)))          # room again
    def test_submit_rejected_full_then_drain(self):
        pp=PartitionedProcessor(n_partitions=2,buffer_capacity=2)
        self.assertEqual(pp.submit(Event("1","k",0,1.0)),"buffered")
        self.assertEqual(pp.submit(Event("2","k",1,1.0)),"buffered")
        self.assertEqual(pp.submit(Event("3","k",2,1.0)),"rejected_full")
        self.assertEqual(pp.drain(),["applied","applied"])
        self.assertEqual(pp.submit(Event("3","k",2,1.0)),"buffered")
        pp.drain(); self.assertEqual(pp.stats["applied"],3)
        self.assertEqual(pp.stats["rejected_full"],1)
    def test_checkpoint_file_roundtrip_with_buffer(self):
        pp=PartitionedProcessor(n_partitions=4,buffer_capacity=100)
        events=synthetic_stream(3000)
        for e in events[:1500]: pp.process(e)
        for e in events[1500:1600]: pp.submit(e)   # buffered, not processed
        with tempfile.TemporaryDirectory() as d:
            path=os.path.join(d,"state.json")
            pp.checkpoint_to_file(path)
            self.assertTrue(os.path.exists(path))
            self.assertFalse(os.path.exists(path+".tmp"))
            restored=PartitionedProcessor.restore_from_file(path)
        self.assertEqual(len(restored.buffer),100)
        self.assertEqual(restored.windows,pp.windows)
        restored.drain()
        for e in events[1600:]: restored.process(e)
        before={k:dict(v) for k,v in restored.windows.items()}
        for e in events[:500]: restored.process(e)  # replay after restore
        self.assertEqual(before,restored.windows)
    def test_single_processor_checkpoint_file(self):
        p=StreamProcessor(); p.process_many(synthetic_stream(1000)[:500])
        with tempfile.TemporaryDirectory() as d:
            path=os.path.join(d,"state.json"); p.checkpoint_to_file(path)
            restored=StreamProcessor.restore_from_file(path)
        self.assertEqual(restored.windows,p.windows)
        self.assertEqual(restored.seen,p.seen)
if __name__=="__main__": unittest.main()
