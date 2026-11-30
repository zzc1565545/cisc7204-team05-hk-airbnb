# Codebook

## Source and cohort
`listing_id` and review `id` are exact string identifiers. `price_hkd` is a positive numeric advertised snapshot price in HKD. `room_type` is Entire home/apt or Private room. `date` is the review date. `text` is HTML-unescaped, whitespace-normalised comment text. `alpha_tokens` counts alphabetic tokens. `language` and `language_score` are fastText's top language and score, not calibrated truth probabilities. `english_screen` requires English, score at least 0.80 and at least 3 alphabetic tokens. The final cohort requires at least 3 screened reviews per listing in the twelve-month window.

## Price groups
Lower, Middle, Higher use the 33rd and 67th percentiles separately by room type. Ties remain together. Entire-home cutoffs are HKD918.00 and HKD1322.80. Private-room cutoffs are HKD334.55 and HKD481.00. These are groups of advertised prices, not a continuous causal price model.

## Topics
Location covers geographical position, transport, neighbourhood and accessibility. Cleanliness covers cleaning, dirt, hygiene, linen freshness, mould and odour. Space covers size, layout, capacity and crowding. Host service covers host/staff interaction, responsiveness, communication and arrival/departure assistance. Positive and negative mentions both count. A match does not imply praise.

## Metrics
Each topic is binary per review. A listing's topic score is the fraction of its eligible reviews matching the frozen dictionary. `value` is the equally weighted mean of those listing scores, multiplied by 100. `ci_low` and `ci_high` are 95% percentile listing-bootstrap intervals, using 1,000 resamples and seed42. `n_listings` and `n_reviews` are denominators. Separate price groups and room types retain their own denominators.
`coverage_6m_pct` is the share of listings in the fixed twelve-month cohort retaining at least 3 screened reviews in the six months from 28 December2025. Price cutoffs and original denominators stay fixed.

## Reference evaluation
`AI_reference` is the saved semantic AI label. `prediction` is a frozen-dictionary match. TP, FP, FN and TN compare those two. Precision=TP/(TP+FP); recall=TP/(TP+FN). Development and held-out reviews do not overlap. These values are not new independent human agreement estimates. Coordinator-confirmed completion appears separately in team_completion.json.
