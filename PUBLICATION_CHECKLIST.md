# Before public release

- Confirm author names, affiliations and contact details in GitHub metadata.
- Confirm rights to publish derived results and figures, especially the CMX600V data subject to provider access terms. If not approved, remove affected derived outputs and make them available through an authorized access route.
- Select a code license with institutional approval. This archive does not assign one.
- Keep original data and generated caches outside Git tracking.
- Create a tagged GitHub release, then archive through Zenodo if permitted; cite the actual minted DOI.
- Review the final manuscript's availability statement; do not claim an uncreated deposit.

This archive does not contain the editable manuscript or supplement, published third-party papers, raw datasets, or the full local manuscript-editing workspace. Those are not required to run the research code. Historical manifests may name omitted private or raw-derived inputs (for example, the V3 manuscript and cached histories); the 42 frozen source hashes are independently checked by verify_repository.py. Full experimental reruns need the authorized source files.

- V10: verify the TCP logs with `python verify_network_logs.py`; keep the incomplete configuration disclosed. The exact manuscript artwork snapshot is distinct from the archived figure masters: resolve the known Figure 6 routing issue and confirm figure provenance before publication.
- The CMX event table in the local archive is ignored by Git until redistribution rights are confirmed.
