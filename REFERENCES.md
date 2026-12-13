# References and claim boundaries

Primary sources should support scientific claims. Blogs below are supplementary
explanations or hypothesis sources, not substitutes for the papers.

## Primary papers

- Wang et al. (2024), [Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations](https://aclanthology.org/2024.acl-long.510/). Its labels estimate future solvability from a prefix; they are not exact local-equation labels.
- Setlur et al. (2025), [Rewarding Progress: Scaling Automated Process Verifiers for LLM Reasoning](https://arxiv.org/abs/2410.08146). Progress is a change in prover-estimated success probability, not the R3 own-state transition check.
- Shao et al. (2024), [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300). Primary source for the clipped GRPO objective and reference-policy KL term.
- [Save the Good Prefix: Towards Better Training for Process Rewards](https://aclanthology.org/2026.findings-acl.1767/) (Findings of ACL 2026). Cite as related work unless prefix-preserving repair is implemented.
- [Beyond the First Error: Investigating Post-Error Reasoning in Large Language Models](https://aclanthology.org/2025.findings-emnlp.253/) (Findings of EMNLP 2025). Motivates post-error propagation and recovery evaluation.
- Sullivan et al. (2026), [GRPO is Secretly a Process Reward Model](https://proceedings.mlr.press/v306/sullivan26a.html) (ICML 2026). Outcome GRPO can induce implicit prefix-sensitive credit, so process credit itself is not a novelty claim.
- [Reward Granularity in Reinforcement Learning with Verifiable Rewards](https://arxiv.org/abs/2607.02869) (2026). Reward information and assignment granularity must be treated as separate experimental variables.
- Cobbe et al. (2021), [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168). Original GSM8K source and benchmark reference.

## Approved supplementary sources

- [GRPO is Secretly a PRM — authors' explainer](https://coli-saar.github.io/grpo_prm)
- [Qwen2.5-Math process-reward-model blog](https://qwenlm.github.io/blog/qwen2.5-math-prm/)
- [PRIME technical explainer](https://huggingface.co/blog/ganqu/prime)
- [Deliberative Credit Assignment](https://www.lesswrong.com/posts/ucJv7ZJEwtQwAq9yu/deliberative-credit-assignment-dca-making-faithful-reasoning) — hypothesis source only
- [How can LLM RL work despite information-theoretic constraints?](https://www.lesswrong.com/posts/TbrmHshmcQMobveD3/how-can-llm-rl-work-despite-information-theoreticS) — conceptual critique only
- [Improving mathematical reasoning with process supervision](https://www.lesswrong.com/posts/NgKvSk89zTdPfYK2s/improving-mathematical-reasoning-with-process-supervision) — use the original paper for claims
- [o1: a technical primer](https://www.alignmentforum.org/posts/byNYzsfFmb2TpYFPW/o1-a-technical-primer) — speculative conceptual source only
