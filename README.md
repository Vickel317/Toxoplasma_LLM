# Toxoplasmosis risk screening with local language models

Can a language model estimate someone's risk of *Toxoplasma gondii* infection from a lifestyle questionnaire?

We tested three open models on our own server: **Mistral 7B**, **Llama 3.1 8B** and **Qwen2.5 7B**. Each one reads a person's answers about food, water, soil and cats, then gives a risk score from 0 to 100 and its reasons. We compared the scores with real blood test results.

> **This is research, not a diagnosis.** Only a blood test can confirm an infection.

## What we asked and what we found

| Question | Answer |
|---|---|
| **1. Can the models screen without training?** | Yes in Makassar (ROC-AUC 0.77 to 0.81). No in Jakarta (0.51 to 0.55, close to guessing). |
| **2. Does giving them research papers (RAG) help?** | No. In Makassar, the scores of all three models dropped by 0.08 to 0.12. |
| **3. Can we trust their reasons?** | Mostly. At most 10% of the reasons we could check contradicted the person's answers. But 8% to 26% of the Makassar reasons wrongly said pregnancy raises the chance of infection. |
| **4. Does fine-tuning (LoRA, QLoRA) help?** | Not for ranking people. LoRA did make the yes/no percentages more realistic (lower Brier score). |

### ROC-AUC in Makassar

0.5 is guessing and 1.0 is perfect. The best language model is in bold.

| Method | Mistral 7B | Llama 3.1 8B | Qwen2.5 7B |
|---|---|---|---|
| Untrained, score 0 to 100 | 0.790 | 0.809 | 0.771 |
| With papers, score 0 to 100 | 0.671 | 0.729 | 0.693 |
| Untrained, yes or no | 0.803 | 0.806 | **0.822** |
| LoRA, yes or no | 0.631 | 0.799 | 0.812 |
| QLoRA, yes or no | 0.780 | 0.742 | 0.793 |

Logistic regression, a standard machine learning method, scored higher than all of them: **0.878**.

## What is not in this repo

| Missing | Why | How to get it |
|---|---|---|
| Questionnaire data | It holds people's health answers and blood test results | See [Data](#data) |
| The 34 research papers, and the search index made from them | Copyright | See [Papers](#papers), then run `build_index.py` |
| Model answers for each person | They repeat people's answers and include their blood test results | Run the scripts on your own copy of the data |
| Trained LoRA adapters | They were trained on people's answers and could memorise them | Not shared |

## Setup

You need Linux, Python 3.12 and an NVIDIA GPU with about 16 GB of free memory.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.14.1 transformers==5.20.2 accelerate==1.15.0 peft==0.22.0 bitsandbytes==0.50.2 \
    sentence-transformers==6.2.0 pypdf==6.21.4 pandas==3.1.0 numpy==2.5.4 scikit-learn==1.9.1 scipy==1.18.1
```

Llama needs permission from Meta. Ask for access on its [Hugging Face page](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), then run `hf auth login`.

### Choosing the model

The scripts use Llama. To use another model, change the `MODEL = ...` line in `run_no_papers.py`, `finetune_lora.py` and `chat.py`. The other scripts follow automatically.

| Model | Name to use |
|---|---|
| Mistral 7B | `mistralai/Mistral-7B-Instruct-v0.3` |
| Llama 3.1 8B | `meta-llama/Llama-3.1-8B-Instruct` |
| Qwen2.5 7B | `Qwen/Qwen2.5-7B-Instruct` |

Use a separate copy of the project for each model, because the result files have the same names.

## Try it without any data

This runs three made-up people, so you can check that everything works:

```bash
python scripts/run_no_papers.py --test
```

## Run the full experiment

Run everything from the main project folder. These examples use Makassar.

```bash
# 1. Ask the model about each person, without papers
python scripts/run_no_papers.py --data data/makassar_llm_text.csv --name makassar

# 2. Build the paper search, then ask again with papers
python scripts/build_index.py
python scripts/run_with_papers.py --data data/makassar_llm_text.csv --name makassar

# 3. Score a run, and test if two runs really differ (DeLong test)
python scripts/score.py results/no_papers_makassar.jsonl
python scripts/compare.py results/no_papers_makassar.jsonl results/with_papers_makassar.jsonl

# 4. Yes/no scoring: untrained, LoRA, then QLoRA (5-fold cross-validation)
python scripts/finetune_lora.py --data data/makassar_llm_text.csv --name makassar --epochs 0
python scripts/finetune_lora.py --data data/makassar_llm_text.csv --name makassar
python scripts/finetune_lora.py --data data/makassar_llm_text.csv --name makassar --qlora
```

For Jakarta, use `--data data/toxo_llm_text.csv --name 186` in steps 1 and 2. Fine-tuning was done on Makassar only.

## What each script does

| Script | What it does |
|---|---|
| `prepare_data.py` | Cleans the Jakarta questionnaire and removes free-text answers |
| `make_profiles.py` | Turns coded answers into a short English text for each person |
| `run_no_papers.py` | Asks the model for a risk score and reasons |
| `build_index.py` | Cuts the papers into 742 searchable passages |
| `run_with_papers.py` | Finds 5 passages for each person, then asks the model again |
| `score.py` | Compares the risk scores with the blood tests |
| `compare.py` | Tests if two runs really differ |
| `combine_runs.py` | Averages several runs of the same model |
| `reparse.py` | Recovers answers that had small formatting mistakes |
| `check_factors.py` | Counts the reasons each model gave |
| `auto_checks.py` | Finds reasons that contradict the person or wrongly blame pregnancy |
| `finetune_lora.py` | Yes/no scoring, LoRA and QLoRA |
| `train_lora_all.py` | Trains one final Llama adapter on everyone, for a website prototype |
| `chat.py`, `chat_rag.py` | Chat in the terminal, without and with papers |
| `test_mistral.py` | Checks that Mistral loads and answers |

`results/` holds the summary numbers. The scripts there and `auto_checks.py` are the ones we used on our server. They contain fixed folder paths and need the private files, so change the paths before you run them.

## Data

The model scripts need a CSV file with these columns:

| Column | Meaning |
|---|---|
| `row_id` | A different whole number for each person |
| `text` | The person's answers, written as English text |
| `serostatus` | Blood test result: 1 is positive, 0 is negative. The model never sees this when it scores a person |

- **Makassar:** 182 pregnant women, 33% positive. The data comes from [Polanunu et al., 2021](https://doi.org/10.1371/journal.pone.0245572).
- **Jakarta:** 186 people living with HIV, 66% positive. The data comes from [Ichwan et al., 2025](https://doi.org/10.1109/ICISS66954.2025.11389500) and is not public.

**Never commit real people's answers to this repo.** The `.gitignore` blocks everything except a short list of safe files.

## Papers

Download the PDFs yourself and save them in `papers/` with these file names. The name becomes the source shown next to an answer.

<details>
<summary>Show all 34 papers</summary>

| File name | Title | Journal or publisher | Link |
|---|---|---|---|
| `Almeria_2021_FoodborneTransmissionToxoplasma.pdf` | Foodborne transmission of Toxoplasma gondii infection in the last decade. An overview | Research in Veterinary Science | [10.1016/j.rvsc.2020.10.019](https://doi.org/10.1016/j.rvsc.2020.10.019) |
| `Assoah_2025_ToxoplasmaGondiiPregnantWomen.pdf` | Co-infections and risk factors of Toxoplasma gondii infection among pregnant women in Ghana: A facility-based cross-sectional study | PLOS One | [10.1371/journal.pone.0324950](https://doi.org/10.1371/journal.pone.0324950) |
| `Blaga_2019_ToxoplasmaGondiiBeef.pdf` | Toxoplasma gondii in beef consumed in France: regional variation in seroprevalence and parasite isolation | Parasite | [10.1051/parasite/2019076](https://doi.org/10.1051/parasite/2019076) |
| `Calero-Bernal_2023_ToxoplasmaGondiiEuropeanSeroprevalence.pdf` | Anti-Toxoplasma gondii Antibodies in European Residents: A Systematic Review and Meta-Analysis of Studies Published between 2000 and 2020 | Pathogens | [10.3390/pathogens12121430](https://doi.org/10.3390/pathogens12121430) |
| `Cheraghi_2026_ToxoplasmaGondiiDrugUsersIran.pdf` | Serosurvey of Toxoplasmosis Among Drug Users in Fars Province, Southern Iran: A Cross‐Sectional Study | Health Science Reports | [10.1002/hsr2.73057](https://doi.org/10.1002/hsr2.73057) |
| `Deng_2020_ToxoplasmaGondiiSoil.pdf` | Digging into Toxoplasma gondii infections via soil: A quantitative microbial risk assessment approach | Science of The Total Environment | [10.1016/j.scitotenv.2020.143232](https://doi.org/10.1016/j.scitotenv.2020.143232) |
| `Dubey_2021_ToxoplasmaGondiiHumanOutbreaks.pdf` | Outbreaks of clinical toxoplasmosis in humans: five decades of personal experience, perspectives and lessons learned | Parasites & Vectors | [10.1186/s13071-021-04769-4](https://doi.org/10.1186/s13071-021-04769-4) |
| `Egorov_2018_EnvironmentalRiskFactors.pdf` | Environmental risk factors for Toxoplasma gondii infections and the impact of latent infections on allostatic load in residents of Central North Carolina | BMC Infectious Diseases | [10.1186/s12879-018-3343-y](https://doi.org/10.1186/s12879-018-3343-y) |
| `Fatmawati_2023_ToxoplasmaGondiiDairyGoatsEastJava.pdf` | Serological survey of immunoglobulin G from Toxoplasma gondii infection in dairy goats in East Java, Indonesia | Veterinary World | [10.14202/vetworld.2023.1926-1932](https://doi.org/10.14202/vetworld.2023.1926-1932) |
| `Giese_2024_ToxoplasmaGondiiChildrenGermany.pdf` | Toxoplasma gondii Infections and Associated Factors in Female Children and Adolescents, Germany | Emerging Infectious Diseases | [10.3201/eid3005.231045](https://doi.org/10.3201/eid3005.231045) |
| `Hussain_2017_ToxoplasmaFoodSupply.pdf` | Toxoplasma gondii in the Food Supply | Pathogens | [10.3390/pathogens6020021](https://doi.org/10.3390/pathogens6020021) |
| `Lampejo_2022_ToxoplasmaHIVPregnantWomen.pdf` | Toxoplasma gondii infection in HIV-infected pregnant women: epidemiology and risks of mother-to-child transmission | Pan African Medical Journal | DOI 10.11604/pamj.2022.42.275.33160 (the DOI link is broken, so search by title) |
| `Lee_2024_ToxoplasmaGondiiHIVAsiaPacific.pdf` | Risk factors for toxoplasmosis in people living with HIV in the Asia-Pacific region | PLOS ONE | [10.1371/journal.pone.0306245](https://doi.org/10.1371/journal.pone.0306245) |
| `Li_2022_ToxoplasmaGondiiPetCatsOwnersChina.pdf` | Toxoplasma gondii infection in pet cats and their owners in northeastern China:an important public health concern | BMC Veterinary Research | [10.1186/s12917-021-03110-6](https://doi.org/10.1186/s12917-021-03110-6) |
| `LopezUrena_2022_OocystsSoilWaterProduce.pdf` | Contamination of Soil, Water, Fresh Produce, and Bivalve Mollusks with Toxoplasma gondii Oocysts: A Systematic Review | Microorganisms | [10.3390/microorganisms10030517](https://doi.org/10.3390/microorganisms10030517) |
| `MarinGarcia_2022_ToxoplasmaInFoods.pdf` | Toxoplasma gondii in Foods: Prevalence, Control, and Safety | Foods | [10.3390/foods11162542](https://doi.org/10.3390/foods11162542) |
| `Mohammed_2025_ToxoplasmaSudanMetaAnalysis.pdf` | Toxoplasmosis landscape: a systematic review and meta-analysis of seroprevalence in healthy and non-healthy individuals in Sudan (1990–2025) | BMC Infectious Diseases | [10.1186/s12879-025-11265-y](https://doi.org/10.1186/s12879-025-11265-y) |
| `Perdana_2025_ToxoplasmaGondiiIndonesia.pdf` | Seroprevalence of anti-Toxoplasma IgG among the human population in Indonesia: a systematic review and meta-analysis | BMC Public Health | [10.1186/s12889-025-21317-2](https://doi.org/10.1186/s12889-025-21317-2) |
| `Pinto-Ferreira_2019_ToxoplasmosisTransmissionOutbreaks.pdf` | Patterns of Transmission and Sources of Infection in Outbreaks of Human Toxoplasmosis | Emerging Infectious Diseases | [10.3201/eid2512.181565](https://doi.org/10.3201/eid2512.181565) |
| `Retmanasari_2017_ToxoplasmaGondiiMiddleJava.pdf` | Prevalence and Risk Factors for Toxoplasmosis in Middle Java, Indonesia | EcoHealth | [10.1007/s10393-016-1198-5](https://doi.org/10.1007/s10393-016-1198-5) |
| `Rezanezhad_2017_ToxoplasmaGondiiHIVIran.pdf` | Seroprevalence of Toxoplasma gondii among HIV Patients in Jahrom, Southern Iran | Korean Journal of Parasitology | [10.3347/kjp.2017.55.1.99](https://doi.org/10.3347/kjp.2017.55.1.99) |
| `Salari_2025_ToxoplasmaPregnantWomenGlobal.pdf` | Global seroprevalence of Toxoplasma gondii in pregnant women: a systematic review and meta-analysis | BMC Pregnancy and Childbirth | [10.1186/s12884-025-07182-2](https://doi.org/10.1186/s12884-025-07182-2) |
| `Schumacher_2021_ToxoplasmaGondiiVenisonOutbreak.pdf` | Toxoplasmosis Outbreak Associated With Toxoplasma gondii-Contaminated Venison—High Attack Rate, Unusual Clinical Presentation, and Atypical Genotype | Clinical Infectious Diseases | [10.1093/cid/ciaa285](https://doi.org/10.1093/cid/ciaa285) |
| `Shapiro_2019_EnvironmentalTransmissionToxoplasma.pdf` | Environmental transmission of Toxoplasma gondii: Oocysts in water, soil and food | Food and Waterborne Parasitology | [10.1016/j.fawpar.2019.e00049](https://doi.org/10.1016/j.fawpar.2019.e00049) |
| `Shuralev_2018_ToxoplasmaGondiiCatsHumansRussia.pdf` | Toxoplasma gondii seroprevalence in goats, cats and humans in Russia | Parasitology International | [10.1016/j.parint.2017.10.014](https://doi.org/10.1016/j.parint.2017.10.014) |
| `Sint_2023_ToxoplasmaSlaughterhouseMyanmar.pdf` | Seroprevalence and associated risk factors of Toxoplasma gondii infection among slaughterhouse workers in Yangon Region, Myanmar: A cross-sectional study | PLOS ONE | [10.1371/journal.pone.0284352](https://doi.org/10.1371/journal.pone.0284352) |
| `Tong_2023_ToxoplasmaGondiiSemen.pdf` | Presence of Toxoplasma gondii tissue cysts in human semen: Toxoplasmosis as a potential sexually transmissible infection | Journal of Infection | [10.1016/j.jinf.2022.10.034](https://doi.org/10.1016/j.jinf.2022.10.034) |
| `Tuda_2017_ToxoplasmaNorthSulawesi.pdf` | Seroprevalence of Toxoplasma gondii in humans and pigs in North Sulawesi, Indonesia | Parasitology International | [10.1016/j.parint.2017.04.011](https://doi.org/10.1016/j.parint.2017.04.011) |
| `Ullmann_2024_OralSexToxoplasmaTransmission.pdf` | Oral Sex as a Potential Route for Toxoplasma Gondii Transmission: Experiment with Human Semen and Laboratory Mice Model | Acta Parasitologica | [10.1007/s11686-024-00848-5](https://doi.org/10.1007/s11686-024-00848-5) |
| `WHO_2025_ToxoplasmaDrinkingWater.pdf` | Toxoplasma gondii: background document for the WHO guidelines for drinking-water quality and the WHO guidelines on sanitation and health | World Health Organization | [10.2471/b09235](https://doi.org/10.2471/b09235) |
| `Wang_2017_ToxoplasmaHIVMetaAnalysis.pdf` | Elevated seroprevalence of Toxoplasma gondii in AIDS/HIV patients: A meta-analysis | Acta Tropica | [10.1016/j.actatropica.2017.08.001](https://doi.org/10.1016/j.actatropica.2017.08.001) |
| `Wang_2017_ToxoplasmaImmunocompromised.pdf` | Toxoplasma gondii Infection in Immunocompromised Patients: A Systematic Review and Meta-Analysis | Frontiers in Microbiology | [10.3389/fmicb.2017.00389](https://doi.org/10.3389/fmicb.2017.00389) |
| `Yenilmez_2019_ToxoplasmaGondiiHIV_CD4.pdf` | Difference in Toxoplasma gondii Seroprevalence Rates Due to Low and High CD4 Counts in Patients with HIV/AIDS | Turkish Journal of Parasitology | [10.4274/tpd.galenos.2019.6457](https://doi.org/10.4274/tpd.galenos.2019.6457) |
| `Yilmaz_2021_ToxoplasmaGondiiBloodDonors.pdf` | Assessment of seroprevalence of Toxoplasma gondii in blood donors applied to the blood center of Gazi University Hospital | Iranian Journal of Microbiology | [10.18502/ijm.v13i2.5986](https://doi.org/10.18502/ijm.v13i2.5986) |

</details>

## Limits

- The groups are small and each comes from one city, so the results may not hold elsewhere.
- The score shows who may need a blood test first. It does not replace the test.
- The models can give reasons that sound right but are wrong, so a person must check them.

## Team

- Vickelsteins August Santoso
- Timothy Jonathan Imannuel
- Supervisor: Feri Setiawan

BINUS University International, Computer Science, 2026
