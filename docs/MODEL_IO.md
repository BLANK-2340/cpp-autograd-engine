# Versioned MLP model format

## Temporary entry collision safety (December 2, 2026)

Atomic saves reject any pre-existing sibling `.tmp` directory entry, including
dangling symbolic links, before calling the serializer. The earlier `exists`
check followed links and missed dangling ones: opening the temporary stream
could create the foreign target and publish the link rather than a regular
checkpoint. The helper now uses non-following `symlink_status`. Regression
tests cover both link states through the shared helper and both checkpoint APIs,
preserve foreign targets/links and the original checkpoint, and verify ordinary
overwrite and owned-temporary cleanup. Numeric checkpoint formats are unchanged.

This is still a single-writer contract in a trusted directory, not a race-safe
exclusive-create primitive: another process can change entries between the
status check and open. No inter-process locking, adversarial-directory guarantee,
permission hardening or crash-durability guarantee is added.

The header-only `autograd/model_io.hpp` adds dependency-free persistence for the
numeric `MLP`. It serializes architecture plus parameters—not tape nodes,
gradients, optimizer state or executable code.

## API and demo

```cpp
#include "autograd/model_io.hpp"
#include <fstream>

autograd::MLP model({2, 4, 1}, 42);
std::ofstream output("model.agmlp");
autograd::save_model(output, model);
output.close();

std::ifstream input("model.agmlp");
autograd::MLP restored = autograd::load_model(input);
```

String helpers `serialize_model` and `deserialize_model` are also available.
Run `./build/model_io_demo`, or use `bash scripts/check.sh` to build and run
the complete suite.

For an opt-in path save that does not expose a partially written checkpoint:

```cpp
autograd::save_model_atomic("model.agmlp", model);
```

This writes `model.agmlp.tmp` in the destination directory, flushes and closes
the complete versioned stream, then renames it over the destination. A write or
replacement failure leaves an existing destination unchanged and removes the
temporary file. An already present `.tmp` sibling is rejected rather than
overwritten, so callers can investigate or recover it.

## Format contract

Version 1 is a whitespace-delimited, locale-independent text format:

```text
AUTOGRAD_MLP 1
widths <count> <width...>
parameters <count>
<one finite double per parameter>
end
```

Parameters retain the MLP's flat layer/neuron/weights/bias order. Saving uses the
classic locale, scientific notation and `std::numeric_limits<double>::max_digits10`;
this is sufficient for an exact finite-double round trip on conforming C++17
implementations. The human-readable format is deterministic for the same model.

The loader rejects unknown versions, invalid or excessive layer counts, zero
widths, architectures above 10,000,000 parameters, mismatched counts, nonfinite
parameters, truncated input and trailing tokens. It validates the whole document
before returning a model. This cap prevents a small untrusted document from
requesting unbounded allocation; the format is not a hardened sandbox for
hostile inputs.

## Scope and limitations

This is a reproducibility checkpoint for the educational CPU MLP. It is not a
general interchange standard and has no backward-compatibility promise beyond
explicitly supported versions. It does not preserve optimizer state, tape graphs,
gradients, metadata or checksums. The atomic helper assumes a single writer for
each destination and relies on the host filesystem's same-directory rename
semantics; it does not fsync file or directory metadata, coordinate processes or
guarantee crash durability. On platforms that cannot replace an existing file by
rename, overwriting fails safely and the old checkpoint remains. Callers remain
responsible for secure file permissions and storage integrity.

