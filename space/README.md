---
title: Kenya Soil Advisor
emoji: 🌱
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Prototype soil advisor for Kakamega and Trans Nzoia (MCP + Gemini)
---

# Kenya Soil Advisor (prototype)

Chat app that answers questions about soil pH and soil organic carbon in Kakamega and
Trans Nzoia counties, with management recommendations.

Every number and recommendation comes from an MCP server whose tools read modelled
soil maps and an indicator table. Google Gemini only phrases the answer, and answers
are checked automatically before they are shown (numbers must come from the tools).

Prototype on legacy soil data; not a substitute for a soil test or extension advice.
Source code: https://github.com/japhethkimeu/kenya-soil-dss
