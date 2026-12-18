# Video Narration Script (190–210 Words)

**Challenge:** Microscopy Hackathon 3 — Challenge 1.3: Decision-Making Forensics  
**Author:** Ayush Kumar Pandey — Department of Physics, Indian Institute of Technology Roorkee, India  
**Exact Spoken Word Count:** 202 words (target: 190–210 words)  
**Estimated Speaking Duration:** 90 s at 135 WPM (97 s at 125 WPM)

---

### Slide 1 (0:00–0:26) — Identical Alternatives, Divergent Choices *(60 words)*

Can we infer what an autonomous microscopy agent values solely from its choices? Exact registration maps all twenty thousand candidate patches onto globally normalized Amplitude2 with zero-pixel error. Crucially, GPT traces zero and one saw identical candidate sets yet agreed only once, giving strong statistical evidence against a single shared policy, with zero observed preference cycles or detectable history dependence.

### Slide 2 (0:26–0:52) — Recovering Interpretable Policy-Specific Preferences *(60 words)*

Because policies differ, zero-shot transfer across unseen traces collapses to three percent, while online history reaches eleven percent. Per-trace physics-informed and autoscaled models reach thirty-eight percent linear and forty-one percent gradient-boosted Top-1 accuracy across full twenty-candidate sets, versus five percent random. Linear accuracy holds at thirty-two percent under zero-pixel-overlap spatial splits, while slot shuffles detect candidate-index bias in trace one.

### Slide 3 (0:52–1:11) — Testing Physical Associations with Co-Registered Channels *(42 words)*

Post-hoc co-registered hidden channels reveal clear physical associations: trace zero associates with strong Phase2 switching and low height roughness, trace one with smooth plateaus, and trace two with high-floor periodic stripes. Even when correlated weights remain ambiguous, predicted choice probabilities stay stable.

### Slide 4 (1:11–1:30) — Designing the Next Experiment to Distinguish Competing Preferences *(40 words)*

Finally, using fitted models and simulated oracles without re-querying GPT, active query selection designs one twenty-patch experiment separating all three preference regimes. Standardizing image scaling and randomizing candidate indices are vital controls. All twenty-five zero-leakage verification tests pass. Thank you.
