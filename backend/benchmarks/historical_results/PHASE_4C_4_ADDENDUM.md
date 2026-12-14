# PHASE 4C.4 ADDENDUM & FORMAL CORRECTION

**Document Title**: Formal Attribution Correction to Phase 4C.4 Provenance Audit Report  
**Target Document**: `PHASE_4C_4_PROVENANCE_AUDIT_REPORT.md`  
**Date**: November 22, 2026  
**Status**: Authoritative Addendum (Non-destructive correction)  

---

### 1. Statement of Correction

In Section 4 and Section 6 of `PHASE_4C_4_PROVENANCE_AUDIT_REPORT.md`, the following attribution was made regarding the conflicting image identifiers (`kodim04, kodim15` and `0801, 0805, 0810`):

> *"The names kodim04, kodim15, 0801, 0805, and 0810 were introduced strictly as an LLM conversational artifact during a prompt summary generation and never existed in code, disk assets, or database records."*

**Correction**: This attribution is formally retracted and replaced. The claim that these identifiers originated exclusively from an LLM conversational artifact is not supported by the available project conversation history.

An earlier Phase 4C.1 report supplied in the project conversation explicitly contained:
- **Kodak**: `kodim01`, `kodim04`, `kodim15`
- **DIV2K**: `0801`, `0805`, `0810`

Therefore, these identifiers were not purely generated *ex nihilo* by an LLM prompt summarizer; they were present in a user-supplied historical report during the Phase 4C.1 conversational review.

---

### 2. Precise Scientific Distinctions

To maintain absolute scientific rigor and avoid speculation, the relationship between the various report representations is established as follows:

1. **Authoritative Executed Workload Inventory (Database & Disk Reality)**:
   - The SQLite database (`PixelForge/backend/pixelforge.db`) and physical disk assets confirm that the 336 Phase 4C benchmark executions were executed strictly on:
     - Procedural Synthetic ($256 \times 256$, `image_id = None`)
     - Kodak: `kodim01.png`, `kodim02.png`, `kodim03.png` ($768 \times 512$, landscape)
     - DIV2K: `0806.png`, `0834.png`, `0887.png` ($2040 \times 1356$, landscape)
   - These 7 targets form the complete and immutable empirical foundation of Phase 4C.

2. **Conflicting Earlier Phase 4C.1 Report**:
   - The conversation history demonstrates that an earlier Phase 4C.1 report supplied to the assistant contained an alternate image inventory listing `kodim01, kodim04, kodim15` and `0801, 0805, 0810`.

3. **Later Written Reports on Disk**:
   - All written markdown reports persisted in `PixelForge/docs/` (`PHASE_4C_REPEATABILITY_GENERALIZATION_REPORT_ORIGINAL.md`, `PHASE_4C_AUDITED_REPORT.md`, `PHASE_4C_2_REVISED_REPORT.md`, and `PHASE_4C_3_RECONCILIATION_REPORT.md`) consistently agree with the database inventory (`kodim01..03` and `0806, 0834, 0887`).

4. **Provenance of Conflicting Identifiers (Unverified)**:
   - The workspace is not initialized as a Git repository (`.git` is absent), and no earlier database snapshots, uncommitted drafts, or report-generator logs are preserved on disk.
   - Whether the earlier Phase 4C.1 report was based on an earlier planned dataset specification, an alternate database snapshot, manual authoring, or an early script revision cannot be verified from available disk artifacts.
   - In accordance with rigorous data-integrity standards, no conjecture or fabricated explanation is adopted. Its original authoring provenance remains classified as **UNVERIFIED**.

5. **Historical Confirmation**:
   - The project record confirms that the conflicting identifiers appeared in a user-supplied Phase 4C.1 report, and subsequent audits properly reconciled the empirical data to the actual executed records.

---

### 3. Preservation of Artifacts

This addendum accompanies `PHASE_4C_4_PROVENANCE_AUDIT_REPORT.md` without modifying historical text, maintaining a complete, auditable provenance chain leading to the final Phase 4C.5 baseline sign-off.
