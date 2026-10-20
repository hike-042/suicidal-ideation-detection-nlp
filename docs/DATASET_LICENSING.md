# Public Dataset Investigation (no access requested)

*2026-10-20. Research only. Nothing has been downloaded, no agreement accepted, no application sent.*

| | UMD Reddit Suicidality Dataset | Reddit C-SSRS Suicide Dataset |
|---|---|---|
| **Official source** | Philip Resnik, UMD: https://psresnik.github.io/umd_reddit_suicidality_dataset.html | Zenodo: v1 https://zenodo.org/records/2667859 (2019, 500 users); v2 https://zenodo.org/records/4543776 (2021, 448 users per description) |
| **Access procedure** | Application emailed to the maintainer: a cover letter of at most 2 pages plus the research protocol and **IRB approval documentation**. A 3-member committee must approve **unanimously**. | Open download, no application. |
| **Licence / agreement** | No standard licence; access is governed by the approved application. The page does not describe a separate signed DUA. | **CC BY 4.0** on both Zenodo records (attribution required). |
| **Commercial use** | Not addressed on the page; assume research only unless the committee says otherwise. | CC BY 4.0 allows it **for the dataset compilation**, but see the Reddit caveat below. |
| **Redistribution** | Copies must carry a README saying the researcher must be contacted before any further redistribution; requests from outside your own supervisees go to the committee. | Allowed under CC BY 4.0 for the compilation, subject to the Reddit caveat. |
| **Ethics / approvals** | IRB or equivalent ethics-panel approval is **mandatory**. "Documentation of review by an advisor or supervisor does not satisfy this requirement." Must follow Benton et al. (2017) ethical principles. | None stated on the Zenodo pages. Your institution may still require ethics review for mental-health data. |
| **Storage / security** | Example expected practice: password-protected servers, access limited by group permissions; must be able to list everyone who had access. | Not specified. |
| **Retention / deletion** | Not specified on the page; would be set in the application's data-management statement. | Not specified. |
| **Data and labels** | De-identified posts (user names replaced with IDs). Crowdsourced labels for 621 SuicideWatch users + 621 controls; expert labels for 245 + 245 controls, on a **4-point user-level scale**: no, low, moderate, severe risk. | v1: 5 labels (Supportive, Indicator, Ideation, Behavior, Attempt), psychiatrist-annotated, κ ≈ 0.73–0.79. v2: Supportive, Ideation, Behavior, Attempt. **User-level** labels. |
| **Fits our use?** | Research-grade evaluation, yes, if approved. Labels are user-level and have **no harm-to-others class**, so they do not map one-to-one onto our 4 post-level labels. | Same mismatch: user-level, C-SSRS severity, no harm-to-others class. Most useful as a **distress and ideation evaluation slice**, not as direct training labels. |

## Reddit content caveat (applies to both)
Both datasets consist of Reddit posts. Reddit's Data API terms reportedly grant no right to use user content for ML or AI training beyond what the terms expressly allow, and say rights-holder consent is needed. Non-commercial research access is described as permitted. These findings come from secondary sources; **I have not read the current primary terms** (redditinc.com/policies/data-api-terms). A CC BY 4.0 licence on a compilation may not override the rights of the original authors or the platform.
**Implication:** treat both as **non-commercial research and evaluation data** until the primary terms (and, for a BE project, your college's ethics committee) say otherwise.

## Suggested path, pending your approval
1. Read Reddit's primary Data API terms and the User Agreement.
2. Ask your college or guide whether an IRB/ethics review is available. UMD requires it, and a supervisor sign-off is not enough.
3. If approved: use C-SSRS v2 **for evaluation only** (a separate slice, never mixed into training), mapping Supportive to LOW and Ideation to MODERATE, with Behavior and Attempt as a separate HIGH-self check. Report it as cross-dataset generalization, with the label-mapping caveat.
4. Apply to UMD only if a formal ethics approval exists.

## Sources
- UMD dataset page: https://psresnik.github.io/umd_reddit_suicidality_dataset.html
- Zenodo C-SSRS v1: https://zenodo.org/records/2667859 · v2: https://zenodo.org/records/4543776
- Code and paper repo: https://github.com/jpsain/Suicide-Severity
- Reddit API terms, secondary summaries: https://searchenginejournal.com/reddit-paid-api/485172 · https://vorplabs.com/agent-tools/reddit-data-api
