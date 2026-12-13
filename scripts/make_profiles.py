"""Step 2: turn each person's coded answers into a short English profile for Mistral.

Run after prepare_data.py:   python scripts/make_profiles.py
Input : data/clean_186.csv
Output: data/profiles_186.jsonl  (one line per person: pid, label, profile)

The codes below were checked against the Google Form answers in the Raw Data sheet.
`titer` and `serostatus` are NEVER written into the profile.
"""
import json
import pandas as pd

IN_FILE = "data/clean_186.csv"
OUT_FILE = "data/profiles_186.jsonl"

# ---------- codebook (code -> words) ----------
FREQ = {0: "never", 1: "less than twice a month", 2: "2-3 times a month",
        3: "2-3 times a week", 4: "more than 4 times a week"}
GENDER = {0: "a woman", 1: "a man", 2: "a transgender woman"}
EDUCATION = {1: "no schooling", 2: "did not finish primary school",
             3: "did not finish junior high school", 4: "did not finish senior high school",
             5: "did not finish university", 6: "a university degree",
             7: "a postgraduate degree"}
# 0 = does not do the activity, 1 = always ... 4 = never (higher = riskier)
CONDOM = {1: "always", 2: "often", 3: "rarely", 4: "never"}
SWALLOW = {1: "never", 2: "rarely", 3: "often", 4: "always"}
GLOVES = {1: "always", 2: "often", 3: "rarely", 4: "never"}
WASH_AFTER_SOIL = {1: "always", 2: "often", 3: "rarely", 4: "never"}
WASH_EATING = {0: "always", 1: "often", 2: "rarely", 3: "never"}
WASH_COOKING = {1: "always", 2: "often", 3: "rarely", 4: "never"}
EAT_HANDS = {0: "always use cutlery", 1: "rarely eat with their hands",
             2: "often eat with their hands", 3: "always eat with their hands"}
NAIL_CLEAN = {0: "every day", 1: "3-4 times a week", 2: "less than twice a week",
              3: "less than once a month"}
NAIL_CUT = {0: "get regular manicures", 1: "cut their nails regularly",
            2: "rarely cut their nails but keep them clean",
            3: "rarely cut or clean their nails", 4: "rarely cut and never clean their nails"}
HANDLE_MEAT = {0: "never", 1: "1-2 times a week", 2: "3-4 times a week", 3: "every day"}
# washing scale: 0 = does not eat it raw, 1 = never washes ... 4 = always washes
WASH_PRODUCE = {1: "never", 2: "rarely", 3: "often", 4: "always"}
DRINK = {0: "branded bottled water", 1: "refilled gallon water", 2: "piped tap water (PAM)",
         3: "well, river or ground water"}
CLEAN_WATER = {0: "piped water (PAM)", 1: "well, river or ground water"}
NEEDLE_SHARE = {0: "never", 1: "rarely", 2: "often", 3: "always"}
TATTOO_STERILE = {0: "very sure", 1: "sure", 2: "unsure", 3: "not sure"}

ASSETS = {"has_fridge": "a fridge", "has_ac": "air conditioning", "has_water_heater": "a water heater",
          "has_wifi": "home WiFi", "has_10g_gold": "at least 10 g of gold",
          "has_computer": "a computer", "has_motorcycle": "a motorcycle", "has_car": "a car",
          "has_tv_32_inch_more": "a TV of 32 inches or more", "owns_land": "land",
          "electricity_capacity_1300_watt_or_more": "electricity of 1,300 W or more",
          "cooking_fuel": "a larger LPG gas cylinder for cooking"}

FOODS = [("ruminants", "beef, goat or lamb"), ("poultry", "chicken or duck"),
         ("fish_shrimp", "fish or shrimp"), ("seafood", "shellfish, squid or other seafood")]


def times(n, word):
    return f"{n} time{'s' if n != 1 else ''} {word}"


def profile(r):
    s = []
    # About the person
    s.append(f"This person is {GENDER[r.gender]}, aged {r.age}, with {EDUCATION[r.education]}.")
    if r.sex_worker == 1:
        s.append("They are a sex worker.")

    # Wealth
    has = [v for k, v in ASSETS.items() if r[k] == 1]
    lacks = [v for k, v in ASSETS.items() if r[k] == 0]
    s.append("At home they have " + (", ".join(has) if has else "none of the listed assets") + ".")
    if lacks:
        s.append("They do not have " + ", ".join(lacks) + ".")

    # Food
    food = []
    for key, name in FOODS:
        raw = FREQ[r[f"freq_raw_{key}_consumed_past_year"]]
        grilled = FREQ[r[f"freq_grilled_smoked_{key}_consumed_past_year"]]
        food.append(f"{name}: raw {raw}, grilled or smoked {grilled}")
    s.append("How often they ate these in the past year - " + "; ".join(food) + ".")
    s.append(f"How often they handle or cook raw meat or seafood: {HANDLE_MEAT[r.freq_handling_meat_or_seafood]}.")
    v = r.freq_raw_veggies_consumed_past_year
    s.append(f"They eat raw vegetables {FREQ[v]}"
             + (f" and {WASH_PRODUCE[r.freq_veggie_washing_before_consumption]} wash them under running water first." if r.freq_veggie_washing_before_consumption > 0 else "."))
    f = r.freq_raw_fruit_consumed_past_year
    s.append(f"They eat raw fruit {FREQ[f]}"
             + (f" and {WASH_PRODUCE[r.freq_fruit_washing_before_consumption]} wash it under running water first." if r.freq_fruit_washing_before_consumption > 0 else "."))

    # Water and soil
    s.append(f"They drink {DRINK[r.drinking_water_source]} and use {CLEAN_WATER[r.clean_water_source]} for bathing and washing.")
    soil = r.freq_soil_contact_activity_past_year
    if soil == 0:
        s.append("They did not garden, farm or touch soil in the past year.")
    else:
        line = f"They garden, farm or touch soil {FREQ[soil]}"
        if r.freq_gloves_use_while_soil_contact_activity_past_year > 0:
            line += f", {GLOVES[r.freq_gloves_use_while_soil_contact_activity_past_year]} wear gloves"
        if r.freq_handwash_after_soil_contact_past_year > 0:
            line += f", and {WASH_AFTER_SOIL[r.freq_handwash_after_soil_contact_past_year]} wash their hands with soap afterwards"
        s.append(line + ".")
    s.append(f"How often cat faeces are found near their home: {FREQ[r.freq_cat_feces_near_home]}.")

    # Cats
    if r.has_cat == 1:
        vet = {1: "have", 0: "have not"}.get(r.cat_to_vet_for_toxoplasma_gondii_check, "have not")
        s.append(f"They kept cats in the past year ({r.num_cats} in total) and {vet} taken a cat to a vet for a Toxoplasma check.")
    else:
        s.append("They did not keep a cat in the past year.")

    # Hygiene
    s.append(f"They {WASH_EATING[r.freq_handwash_before_after_eating_or_drinking]} wash their hands with soap before and after eating.")
    if r.freq_handwash_before_after_preparing_food == 0:
        s.append("They do not prepare meat, seafood or fresh vegetables.")
    else:
        s.append(f"They {WASH_COOKING[r.freq_handwash_before_after_preparing_food]} wash their hands with soap before and after preparing food.")
    s.append(f"They {EAT_HANDS[r.freq_eating_with_hands]}, clean their nails {NAIL_CLEAN[r.freq_cleaning_nails]}, and {NAIL_CUT[r.nail_cutting_routine]}.")

    # Needles and tattoos
    if r.injection_drug_use == 1:
        now = "still inject" if r.currently_using_injection_drugs == 1 else "no longer inject"
        share = NEEDLE_SHARE.get(r.history_of_using_used_needle, "never")
        s.append(f"They have injected drugs, {now}, and {share} shared needles.")
    else:
        s.append("They have never injected drugs.")
    if r.tattoo_history == 1:
        sure = TATTOO_STERILE.get(r.tattoo_needle_sterile, "not sure")
        s.append(f"They have a tattoo and are {sure} the needle was sterile.")
    else:
        s.append("They have never had a tattoo.")

    # Sexual behaviour
    if r.oral_sex_freq_past_year == 0:
        s.append("They had no oral sex in the past year.")
    else:
        s.append(f"They had oral sex {FREQ[r.oral_sex_freq_past_year]}, "
                 f"{CONDOM.get(r.oral_condom_use_freq_past_year, 'never')} used a condom, "
                 f"and {SWALLOW.get(r.freq_swallowing_seminal_fluid_during_oral_sex_past_year, 'never')} swallowed semen.")
    if r.anal_sex_freq_past_year == 0:
        s.append("They had no anal sex in the past year.")
    else:
        s.append(f"They had anal sex {FREQ[r.anal_sex_freq_past_year]} and "
                 f"{CONDOM.get(r.anal_condom_use_past_year, 'never')} used a condom.")
    inj = [w for k, w in [("genital_injured_during_intercourse", "genital"), ("anal_injured_during_intercourse", "anal")] if r[k] == 1]
    if inj:
        s.append(f"They have had {' and '.join(inj)} injuries during sex.")

    # Teeth and mouth (past year; ulcers past 3 months)
    s.append(f"In the past year they had tooth decay or pain {times(r.freq_tooth_decay, '')}".rstrip() + ", "
             f"{r.freq_tooth_loss_extraction} teeth extracted, {r.freq_tooth_loss_natural_causes} teeth lost naturally, "
             f"loose teeth {times(r.freq_loose_teeth, '')}".rstrip() + ", "
             f"and swollen gums or abscesses {times(r.freq_swollen_gums_or_abscess, '')}".rstrip() + ".")
    s.append(f"They had mouth ulcers {times(r.freq_mouth_ulcer_3_months, 'in the past 3 months')}"
             f" and {r.freq_mouth_ulcer_persistent_1_month} that lasted over a month.")
    return " ".join(s).replace("  ", " ")


df = pd.read_csv(IN_FILE)
with open(OUT_FILE, "w", encoding="utf-8") as out:
    for _, row in df.iterrows():
        out.write(json.dumps({"pid": row.pid, "label": int(row.serostatus), "profile": profile(row)},
                             ensure_ascii=False) + "\n")
print(f"Wrote {len(df)} profiles to {OUT_FILE}")
