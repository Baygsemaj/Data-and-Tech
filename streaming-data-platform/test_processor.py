import unittest
from processor import Event, StreamProcessor, synthetic_stream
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
if __name__=="__main__": unittest.main()
