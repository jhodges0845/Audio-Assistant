Research-only adapter. Place these Python modules beside the existing trajectory.py kernel and use its pinned research environment. The import command records a local rights attestation and opaque provenance reference; it cannot establish the truth of that statement. Supply only authorized numeric parameters and authorized local source speech. The import/render commands do not enroll audio or use the network, change defaults, or claim identity quality.

python profile_cli.py import numeric.json authorized.json --authorized --direction deep-to-bright --provenance research-fixture
python profile_cli.py render authorized.json new.wav --direction deep-to-bright --source source.wav

The alternate direction is bright-to-deep. Both destinations must be new. Raw numeric format: schema trajectory-kernel-v1 with arrays exactly as specified by SHAPES. Never use untrusted pickles. Use profile_cli.py for all profile imports and renders. Atomic publication requires a filesystem supporting same-directory hard links.

The envelope version is authorized-trajectory-v2. This adapter targets the trajectory kernel, not the later experimental excitation/high-band variants; it does not claim a new voice-quality result.
Run python paired_gate.py validation.csv planned-ids.txt for a validation-only audit. Supply the predeclared validation ID list independently of measured rows. Incomplete finite pairs produce a neutral fallback, not a winning gain. The command never writes a lock or evaluates held-out speech. Existing research and application defaults are unchanged. Repository GPL-3.0 terms apply; authorization to use speech or profiles is separate.


## Opt-in local paired training

Install the pinned research dependencies, including scikit-learn 1.8.0. The
standalone trainer shares the existing ridge/cluster/random-feature fitting
routine; it uses the same monotone alignment costs as the research DTW C code
without a native compilation dependency. It does not import the old corpus
loader or evaluate held-out speech.

Create a local JSON manifest (example schema below; filenames are placeholders,
not included assets). Include 2–480 authorized *training* pairs with matching
transcripts and unique IDs/texts. Use relative paths under the manifest
directory, mono 16 kHz PCM16, 40 ms–30 s per WAV. Total training samples across
all files are bounded at 51 million (the original expanded 480-pair research recipe
requires 50,282,721 samples). List at least one reserved ID/text before
fitting; reserved recordings are never opened. Duplicate normalized training
or reserved text/IDs and duplicate training PCM content are rejected.

```json
{
  "version": "paired-training-v1",
  "direction": "deep-to-bright",
  "authorization": true,
  "provenance": "local-authorized-pair",
  "training": [
    {"id": "pair1", "source": "s1.wav", "target": "t1.wav", "source_text": "Line one.", "target_text": "Line one."},
    {"id": "pair2", "source": "s2.wav", "target": "t2.wav", "source_text": "Line two.", "target_text": "Line two."}
  ],
  "reserved": [{"id": "test1", "text": "Unseen line."}]
}
```

```sh
python training_cli.py manifest.json numeric.json --direction deep-to-bright --authorized
python profile_cli.py import numeric.json authorized.json --direction deep-to-bright --authorized --provenance local-authorized-pair
python profile_cli.py render authorized.json new.wav --direction deep-to-bright --source source.wav
```

Use the reversed training pairs and bright-to-deep direction for the reverse
experiment. These labels retain the specific research pitch-ratio constraint;
they do not classify speakers or describe all voices. A minimal valid manifest
is not a quality benchmark. Training may be CPU/memory intensive. The numeric
file is published atomically without overwrite; stdout reports a count and hash,
not transcripts, recordings or profile weights. Keep the manifest, recordings,
numeric profile and authorized envelope local. No network or inference access
to the target is required. Rights, actual transcript accuracy, identity,
recording independence, and truth/completeness of the reserved list are the
operator's responsibility: the schema cannot verify them. Do not claim
generalization or perceived quality from technical fixtures.

For a local training-time split receipt, add `--split-receipt` to
`training_cli.py` and save its stdout privately **before** evaluating any
reserved recording. The single JSON record binds the exact output profile
bytes and direction to the decoded training PCM fingerprints and the
training/reserved ID–normalized-text pairs. Each entry fingerprint hashes
the UTF-8 compact JSON array `[id, normalized_text]` without ASCII escaping.
Training entries preserve manifest order, with corresponding source/target
PCM digest pairs in the same order; reserved entries are sorted. PCM hashes cover little-endian mono PCM16 sample bytes, not WAV
headers. The report contains no transcripts, paths, weights or recordings.
Fingerprints can still reveal matches to known inputs; do not publish them.
Before opening any reserved audio, independently retain the SHA256 of the
exact receipt file and the numeric profile. Use the same provenance in the
authorized import as the training manifest; the receipt commits to it too.

```json
{
  "version": "paired-reserved-v1",
  "direction": "deep-to-bright",
  "authorization": true,
  "reserved": [
    {"id": "test1", "source": "held-source.wav", "target": "held-target.wav", "source_text": "Unseen line.", "target_text": "Unseen line."}
  ]
}
```

```sh
python evaluation_preflight.py split-receipt.json numeric.json authorized.json reserved.json --receipt-sha256 YOUR_PINNED_SHA256
```

The preflight checks the pinned receipt bytes, numeric profile bytes,
authorized envelope semantics and provenance, exact reserved set, local
bounded PCM, and no exact PCM overlaps (including repeats inside the
reserved split). It opens reserved recordings only after all metadata,
profile and split checks pass. The v2 output includes the SHA256 of the exact parsed reserved manifest and
the ordered reserved inventory, each row containing the ID/text entry
commitment and source/target decoded little-endian PCM16 SHA256 hashes. The
inventory comes from the same bytes already checked for overlap and sample
limits, without reopening any file. The reserved snapshot hash is the SHA256
of compact, key-sorted ASCII JSON with exactly the fields
`reserved_manifest_sha256` and `reserved_inventory`. It differentiates changed
PCM, order, and manifest bytes. Retain this result independently and
privately before evaluation; repeat preflight with
`--reserved-snapshot-sha256 YOUR_PINNED_SNAPSHOT` to reject changed snapshots.
This is an inspection result, not a render or quality score. Run evaluation
from those same verified snapshots; the tool does not prevent later file
modification, bind code versions, verify semantic duplicates, or isolate
source-only inference by itself. An editable
receipt and its editable hash are not trustworthy timestamps or independent
proof of consent, speaker identity, transcript accuracy, independence or an
untouched split. No paths, transcripts, or recordings are included in this
report, but fingerprints may disclose matches to known inputs and do not
establish anonymity. Keep all inputs, receipts, inventories and hashes private.


## Prospective diagnostic boundary (research API only)

The prospective diagnostic component is not a command-line scorer or a final
evaluation runner. Before any future authorized use an independent custodian
must pin a private `paired-diagnostic-policy-v1` JSON receipt covering
direction, exact numeric profile SHA256, ordered 72-diagnostic and 48-final
preflight inventories with disjoint entry/PCM commitments, their
receipt/manifest/snapshot hashes,
and an explicitly named metric schema. The policy contains no authorization
or default metric thresholds. Hash inequality only establishes distinct committed
entry/PCM bytes; it does not establish distinct normalized prompts or actors.
The existing preflight receipt is phase-agnostic: calling a commitment
"diagnostic" does not qualify its role. Independently reviewed split/role,
source rights, and actual code/environment commitments remain unverified.
The existing collection draft does not produce an authorized diagnostic
receipt. A phase-specific training receipt must be
independently reviewed and pinned; do not repurpose a final receipt.

`run_diagnostic` refuses every phase other than diagnostic before calling
the loader. It supplies only the diagnostic receipt, snapshot and manifest
hashes to an opt-in loader. `load_verified_snapshot` is a separate API, not
a CLI change; it checks the independently pinned manifest bytes before
opening PCM, then returns the exact decoded immutable PCM bytes, ordered
commitments and numeric profile bytes from the verified preflight. The
ordinary preflight still returns its prior report only. The runner checks
the complete ordered panel against the policy before rendering any source.
Its render callback receives only source PCM and numeric profile bytes.
All source renders must complete and pass length and total sample bounds
before any score callback receives a target; an invalid late render prevents
the entire scoring phase. The outputs are immutable PCM bytes, bounded by
the already validated source lengths.

The internal `experimental_adapter.render_source_pcm` callback
accepts immutable little-endian PCM16 and raw numeric profile bytes,
validates the same numeric schema and shares the existing WAV renderer's
kernel and peak quantization. It returns PCM bytes with no file access or
new CLI entrypoint. Use only inside a separately authorized diagnostic
contract; it does not enforce the policy or verify rights on its own.

For a matched source-only control, `render_pitch_control_pcm` accepts the
same immutable inputs and applies the historical pitch carrier (including
its existing high-pass cutoff) and the same PCM quantization, without a
learned spectral correction. Neither callback loads a target. A technical
comparison still needs the same qualified inputs and separately pinned
renderer identities, metric protocol and roles; the current policy alone
does not bind a particular callback or confer permission. No published
speaker, artifact or listening result follows from the synthetic tests.

The opt-in `run_matched_diagnostic` API accepts a separate
`matched-diagnostic-policy-v2` contract with the same split, profile and
metric fields plus `implementations`: an exact mapping of `candidate`,
`control` and `scorer` to three distinct SHA256 commitments. A separately
trusted registry must supply exactly those digest-to-callable entries;
missing, extra or duplicated commitments and duplicate callback objects
are rejected before a snapshot load. A registry match does **not**
measure or authenticate code or environment identity: an independent
custodian must verify the actual bindings. This does not replace a v1
policy or authorize any data.

Each variant receives the same validated immutable source and profile
bytes for all 72 diagnostic pairs. Both complete render panels must pass
the existing per-variant byte bounds before the shared scorer sees a
target. Matching pair rows produce candidate and control means and the
mean per-pair candidate-minus-control difference for each declared
finite numeric metric. Invalid late render/metric rows, nonfinite
differences and invalid means produce no summary. No thresholds, metric
directionality, rank, acceptance, model promotion or final access are
implemented. The v1 single-render API retains its original contract.

For an opt-in matched diagnostic scorer, `diagnostic_scorer.score_pair`
accepts exactly immutable 16 kHz little-endian mono PCM16 source, rendered
and target bytes. The renderer must match source length; target length may
differ. Its fixed metric names (`diagnostic_scorer.METRICS`) are:

- `envelope_db`: mean absolute 52-band centered envelope difference on
  active source frames.
- `delta_db`: mean absolute difference of adjacent-frame envelope
  increments on adjacent active source frames.
- `low_band_energy_db`: rendered sub-65 Hz relative band energy in dB
  (a raw observation, not an error or a lower-is-better score).
- `periodicity_1500_3500_abs_error`: absolute target/rendered 1.5–3.5 kHz
  periodicity difference.
- `upper_band_3500_7500_abs_error_db`: absolute target/rendered 3.5–7.5 kHz
  relative band energy difference in dB.

This callback reuses the existing standalone Python DTW aligner, acoustic
extractor, and WORLD-based artifact function (`pyworld`, as already pinned in
`requirements-world.txt`). It aligns only the source and target, rounds the
target indices, and uses the historical trajectory-study formulas on the
actual **quantized** render bytes, not the original study's floating
waveform. It does not import the historical corpus runner, access any files,
or establish that an alignment is linguistically correct. Constant, invalid,
out-of-bounds, nonfinite or undefined measurements (including missing
adjacent active source frames) are refused, not replaced by a favorable
number. No metric thresholds or model selection are added. The policy must
still bind the actual callable and declare these names; the scorer does not
authorize evaluation itself. These diagnostics are not listening ratings,
voice identity, naturalness or proof that a candidate is qualified.

The callbacks are not hostile-code isolated processes; use independent custody
and trusted implementation/version pins separately. File modification and
incorrect real speaker identity cannot be ruled out by a matching hash.

Invalid, missing, overlapping or reordered commitments/bytes and
missing/nonfinite metric rows fail closed. The diagnostic result is a
private complete-panel mean report, not a model comparison, final test,
permission, validated speaker identity, naturalness or promotion gate.
A separate frozen baseline, metric and acceptance protocol and independently
authorized final evaluator are still required before quality claims. Do not
invoke the API on real recordings without separate verified rights,
complete historical exclusions, acoustic eligibility and custody. No
recording, profile, path, text, or fingerprint from real data belongs in Git.


## Prepare a local collection draft (text only, no recording access)

For a future independently authorized pair, first author and assign distinct
prompts **before any recording or fitting**. The current collection recipe is
60 fit, 72 diagnostic and 48 final prompts. Supply three locally stored UTF-8
headerless ID-tab-text lists and the intended aligner's lowercase ASCII
apostrophe vocabulary (as used by lexical_coverage.py):

~~~sh
python collection_plan.py --fit fit.tsv --diagnostic diagnosis.tsv --final final.tsv --vocabulary words.txt --provenance opaque-plan-id --output private-draft
~~~

The utility uses only Python's standard library. It reads only the specified
text metadata, never looks for recordings or opens WAVs. It validates exact
counts, ID and normalized-text uniqueness across all splits, and complete
dictionary spelling coverage per split. Use natural English sentences with
letters, spaces, apostrophes and ordinary punctuation; spell out numbers.
Use portable IDs (ASCII letters, digits, underscores or hyphens, 1–80
characters); reserved Windows device basenames CON, PRN, AUX, NUL,
COM0–COM9 and LPT0–LPT9 are rejected case-insensitively.
Optional --prior prior.tsv is **already authorized text-only** metadata;
never open prior locked evaluation data to populate it. Omitting prior
metadata is not evidence of no corpus overlap. A lexical Jaccard similarity
of at least 0.8 flags possible near-duplicates (first 1,000 flag pairs kept
privately; total counted). Review flags before freezing a collection plan;
no automatic removal, role swapping or split reallocation is performed.
Dictionary and lexical checks do not establish semantic independence,
actual transcript accuracy, or later acoustic alignment eligibility.

Use a new destination inside access-controlled private storage. The complete
bundle appears under private-draft/plan only after all files are staged;
an existing destination is refused. Under training/ are two
paired-training-v1 drafts with corresponding fit paths and the same final
reservation ID/text list, but no diagnostic or final audio paths. Under
diagnostic/ are separate paired-diagnostic-plan-v1 bookkeeping drafts,
not accepted by the trainer or final preflight. Under custodian/ are separate
paired-reserved-v1 drafts; move them to the independent final custodian's
access-controlled storage before collecting. Each relative WAV path is a
placeholder relative to its manifest directory, for example
recordings/deep/prompt-id.wav. The roles are fixed placeholders, not
identity claims. Deep-to-bright and bright-to-deep draft paths swap exactly.
Directory layout alone does not enforce access separation.

**Every file is an unauthorized draft (authorization:false)**, even the
receipt. Neither the trainer nor final preflight can use these drafts as
authorized manifests. The utility cannot grant consent or collect a voice.
Privately review near-duplicate flags and any prior overlap, independently
retain the exact plan/receipt and draft hashes before collecting, and keep
the final recordings away from model development. Only actual consenting
participants' scope-specific rights, later transcript review, immutable
role/file/PCM binding, and a separate operator/custodian attestation can
turn these drafts into usable manifests. Never set authorization:true merely
because this utility succeeds. Receipt hashes identify the local draft
bytes and text commitments; they are not proof of consent, independence,
trusted time, an immutable recording, or conversion quality. Keep the
whole package private and out of Git, CI, logs and shared storage. The
command prints counts only, not prompt text, identifiers, paths or hashes.
No audio, profile or quality gate is evaluated or changed.
