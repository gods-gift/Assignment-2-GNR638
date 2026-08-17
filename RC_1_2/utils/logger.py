import time

class StageLogger:

    def __init__(self):
        self.start_time = time.time()

    def stage(self, msg):
        print(f"\n{'='*70}")
        print(f"[STAGE] {msg}")
        print(f"{'='*70}")

    def step(self, msg):
        print(f"[STEP] {msg}")

    def info(self, msg):
        print(f"[INFO] {msg}")

    def done(self, msg):
        print(f"[DONE] {msg}")

    def epoch(self, epoch, total):
        print(f"\n[Epoch {epoch+1}/{total}]")

    def timer(self):
        elapsed = time.time() - self.start_time
        print(f"[TIME] {elapsed:.2f} seconds")