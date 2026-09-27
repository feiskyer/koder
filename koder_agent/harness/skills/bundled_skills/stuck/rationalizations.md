# Red-flag rationalizations

If you catch yourself thinking any of these, you are stuck and rationalizing, not working.

| Rationalization | Reality |
|---|---|
| "One more retry will work" (after 2 identical failures) | Same inputs, same code, same failure. Retrying is only valid for transient errors, and you would have evidence of transience. |
| "It's probably a caching / timing / environment flake" | Flakiness is a claim that needs evidence (it passed once, unmodified). Otherwise it is your bug. |
| "Let me add one more print/log and run it again" (3rd time) | Instrumentation rounds without a hypothesis are stalling. State what the print would prove first. |
| "The fix is close, just one more small edit" | Three consecutive "small edits" to the same spot means the mental model is wrong, not the spelling. |
| "I'll rewrite this part from scratch" | A rewrite without a diagnosis re-encodes the same wrong assumption with new syntax. |
| "The test/tool must be wrong" | Possible, but verify it against a known-good case before dismissing it. |
| "I'll just work around it and come back later" | The workaround hides the broken assumption and it will resurface. Diagnose now or escalate now. |
