# What broke and what I did next

| Stage | Observation | Decision and check |
|---|---|---|
| Dataset download | The global Amazon S3 URL returned a regional redirect. | Used the HTTPS endpoint in ap-northeast-1, verified the archive SHA-256 and read COCO records directly from the ZIP. |
| Annotation conversion | Source IDs mix size and ripeness. IDs also restart in the two COCO files. | Mapped explicit category names, keyed annotations within each source split and checked filenames and byte-identical files across splits. Counted 9,777 polygons before and after conversion. |
| GPU runtime | No connected Colab or Kaggle session was available. | Prepared a Colab notebook and used the laptop GPU for the measured run. |
| SAM 3 access | Meta restricts access to the checkpoint. | After approval, downloaded the official checkpoint, verified its SHA-256 and kept it out of Git and both ZIPs. |
| SAM 3 startup | The predictor imported successfully, but the vision encoder needed `timm` when it loaded the first image. | Installed and pinned `timm` 1.0.32, then ran all 20 photos with the original prompt and thresholds. |
| Pre-label review | SAM 3 matched 178 of 186 labels and produced 326 extra masks. | Verified the per-image match counts with SciPy maximum bipartite matching. Added an overlay review because some extras appear to be visible fruit missing from the references. Kept the original scores. |
| Database | Docker was unavailable in the shell. | Ran the SQL in a temporary PostgreSQL 17.12 instance on loopback. Checked rollback, reload, permissions and the alert boundary. Docker Compose remains a separate integration check. |
| Windows output | The console could not print a mathematical comparison symbol in the assistant. | Spelled out the comparison in both languages and reran the database demo. |
| Threshold sweep | At 512 px, the lowest validation count MAE was 2.705 at the default 0.25. Both settings were identical. | Kept that run in `runs/threshold-only`. Specified a 640 px comparison with its cutoff selected on validation, before inspecting test outcomes. Kept the checkpoint and NMS fixed. |
| Conflicting count metrics | At 640 px and 0.35 confidence, test MAE fell 20.4% but total undercount rose to 7.92%. | Separated positive and negative errors. Overcounts fell by 91 and undercounts by only 2. The worst photo contributed 90 of 362 absolute errors. Retained every test photo and both settings in the report. |
| Failure review | Some detections in IMG_1122 appear to be real tomatoes missing from the references. | Kept the original score. Flagged the example for human review alongside the 11 other largest errors. No test labels were changed. |
| Local deployment | Docker Desktop was unavailable and WSL2 reported that the required hypervisor was unavailable. | Tested the 161-image, 1,838-detection snapshot in temporary PostgreSQL, then stopped it. Added a separate Compose job to GitHub Actions. The live Gemini route requires an API key and was tested with a mocked response. |
| Model choice | Small had higher validation mask mAP, yet its 640 px count MAE at fixed 0.25 confidence was higher than nano’s. | Published all four CPU rows and kept the preselected nano comparison. Check count error directly when counts drive the decision. |
