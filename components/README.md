# RRSI components

The RRSI driver lives at the repository root. The CSF mining adapter lives in [tools/rrsi-mine](../tools/rrsi-mine). Each component keeps its native build manifest and license.

| Component | Location | Initial fork revision |
| --- | --- | --- |
| Gear | [components/gear](gear) | [`e4c3e8b1`](https://github.com/candacelabs/gear/commit/e4c3e8b1cd459c12ca0705ff46493e1e6096790c) |
| Lean Agentic | [components/lean-agentic](lean-agentic) | [`a8b10e85`](https://github.com/candacelabs/lean-agentic/commit/a8b10e8597ce835dd6e294a3ef069e3471876945) |
| Ratchets | [components/ratchets](ratchets) | [`7253cda9`](https://github.com/candacelabs/ratchets/commit/7253cda987981148054aac7a2337d711116b828e) |

The initial imports are Git subtree merges. Each source revision is a parent of its import commit, and files can be built from a regular checkout of this repository. To refresh a component, fetch the reviewed fork commit and use `git subtree pull` for its existing prefix.

The shared [contract derivability checker](../tools/contract-parity) accepts normalized evidence from consumer integrations. Database migrations and tool-specific policy stay in their owning applications. Ratchets policies are selected per component, and Gear's GPU training and native deployment code live under its backend and runtime directories.
