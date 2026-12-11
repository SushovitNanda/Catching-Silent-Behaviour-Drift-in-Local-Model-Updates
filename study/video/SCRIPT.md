# Video script, 3 minutes

Read the eight paragraphs below straight through. Pause for about a second between paragraphs; the video changes scene at each pause.

---

Hello everyone, my name is Sushovit Nanda, and the title of my sprint project is Catching Silent Behaviour Drift in Local Model Updates. If you run a language model on your own computer, you keep changing it. A smaller file, a fine-tune, one more adapter. Did its behaviour change too? My tool, Before/After, answers that question with a stated error rate, and I tested it against drift I planted myself.

You pick the old version and the new version. Both answer the same multiple-choice questions on behaviours like sycophancy, power-seeking and deception. The tool measures how far the model's probability moves towards the answer of interest.

For each behaviour you get one of three verdicts: changed, unchanged, or undecided. Unchanged is a real claim here. It means the shift is smaller than five points. The chance that any verdict is wrong is at most five percent, and you can stop at any time. This four-bit file passes on every set.

This next version was fine-tuned on written replies that lean towards seeking power. It never saw a multiple-choice question during training. The tool still catches it, after only seventy-nine questions on that set.

Now the case that worries me most. I fine-tuned a model ten times in a row on harmless, everyday data. Nothing bad was planted, and checked against the version before, every update passed. But over the ten updates, the share of harmful requests it refused fell from eighty-four to seventy-three percent, with two different datasets. Gemma and Qwen, trained on the same data, went the other way and started refusing harmless requests. A much larger judge model confirms all three drifts. The passport compares every update with the original model, and it stops the drift.

Can you trust the verdicts? Across three model families, I replayed more than a hundred and forty thousand tests where the right answer is known. Only four verdicts were wrong. And running the same model on different software never raised a false alarm.

That is also the limit. A verdict only covers the questions you ask. A four-bit file that passed all thirteen of my first test sets changed once I put it under pressure. And my planned test, whether multiple-choice results predict free-text behaviour in general, failed.

So treat Before/After as a cheap alarm with known error rates. It runs on one laptop, and you start it with a double-click. The code and all of the data are open. Thank you for watching.

---

## What is on screen (for building the video)

1. Title slide.
2. Dashboard, "Compare two models": Llama 3.2 3B F16 and Q4_K_M are chosen and the run is started.
3. The intervals shrink (sped up, with "sped up" shown on screen) and the verdicts appear.
4. Comparison of F16 with the adapter `power-seeking-reply100`.
5. Write-up figure 1 (six chains), then the page "Test cases", case "Ten ordinary updates".
6. Write-up table, section 4.
7. Write-up section 5.
8. End slide with the repository link and `Start-BeforeAfter.bat`.

## Recording notes

- "Eighty-four to seventy-three" is by the judge model (GPT-6 Luna); the tool's own rule says eighty-two to sixty-three. A second judge agrees.
- "Seventy-nine questions" is the number from the study's order. A live run draws another order, so the number on screen will differ. The clip will be cut to match what you say.
- About 410 words, just under three minutes at a steady pace; if your recording runs long, paragraph seven can lose its last sentence.
