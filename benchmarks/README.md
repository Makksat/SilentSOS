# SilentSOS temporal VLM benchmark

One minimal CPU-only trial compared three individual frame requests with one ordered three-image request using the same installed `qwen3.5:0.8b` model and the same 17,586-byte landscape image at three timestamps.

| Measurement | 3 individual requests | 1 temporal request |
| --- | ---: | ---: |
| Wall time | 47.486 s | 11.840 s |
| Requests | 3 | 1 |
| Prompt tokens | 546 | 458 |
| Output tokens | 183 | 140 |
| Total tokens | 729 | 598 |
| Valid structured outputs | Yes | Yes |

Measured reductions were 75.1% wall time, 66.7% request count, and 18.0% total tokens for this single controlled trial. Payload sizes were effectively equal because both approaches transmitted the same three images.

The identical-frame trial was also a factual-accuracy check. Individual outputs consistently described a landscape without inventing motion. The temporal output correctly stated that no change was observed and explicitly acknowledged that the three samples did not cover unseen intervals.

`ollama ps` reported the loaded model at 545 MB and 100% CPU. The benchmark client RSS increased by 19,914,752 bytes. Gesture FPS during VLM inference, browser memory, and physical webcam temporal-summary quality were not measured.

Reproduce while the SilentSOS dev server and Ollama are running:

```bash
node scripts/benchmark-temporal.mjs /path/to/384px-image.jpg http://127.0.0.1:5173
```

## Final strict-schema comparison

The release output contract was expanded to require observations, evidence-grounded concerns, alternative explanations, suggested human verification, uncertainty, and evidence limitations. On the same three identical landscape frames:

- `qwen3.5:0.8b` produced malformed JSON at the old 240-token cap. One bounded retry at 420 tokens produced output that failed semantic validation.
- `qwen3-vl:2b-instruct` took 168.639 seconds, used 3,251 prompt tokens and the full 420 output-token cap, and still returned truncated invalid JSON.

The 2B model was therefore not selected. The release keeps `qwen3.5:0.8b` for its earlier validated bounded reports and lower CPU cost, while failing closed when the stricter contextual report cannot be completed reliably. This controlled landscape comparison does not establish accuracy on human interactions.
