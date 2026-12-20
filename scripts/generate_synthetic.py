"""Generate a synthetic product catalog with realistic keyword stuffing.

Each row has product_title, product_desc (HTML, like real marketplace listings), product_cat,
listing_date, plus ground-truth columns that only a synthetic set can have:
  gt_junk_spans   JSON list of [start, end, kind] char spans in product_desc
                  kind = injected (cross-category keywords), gift (generic gift/audience spam),
                         boilerplate (same-category seller blurb, extraneous but not misleading)
  gt_stuff_types  '|'-joined list of the stuffing styles applied ('' = clean)

Hard negatives are built in on purpose: legitimate cross-category words ("for jackets, backpacks,
hats", "sync your digital camera or cell phone"), spec lists ("Windows 7, 8, 10, 11") and
fitment year runs ("1997 1998 1999") are NOT junk.

Usage:  python scripts/generate_synthetic.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import load_config, resolve, set_seed  # noqa: E402

# --------------------------------------------------------------------------------------------
# Vocabulary. Brands are fictional. 'uses' may legitimately mention other categories.
# --------------------------------------------------------------------------------------------
CATS = {
    "Electronics": {
        "weight": 1.3,
        "brands": ["Voltaro", "LinkCore", "Nexvio", "PortaGear", "Sonique"],
        "keywords": ["wireless earbuds", "bluetooth speaker", "fast phone charger", "smart watch",
                     "4k hdmi cable", "gaming headset", "usb c hub", "power bank", "noise cancelling headphones",
                     "iphone case", "laptop stand", "webcam"],
        "products": [
            {"noun": "USB to RS-232 Serial Adapter", "adj": ["DB9 Male", "FTDI Chipset", "RX/TX Status LEDs"],
             "specs": {"Chipset": ["FTDI FT232RL", "Prolific PL2303"], "Cable Length": ["3 ft", "6 ft"],
                       "Surge Protection": ["10KV", "15KV"]},
             "features": ["Adds one RS-232 serial port through any available USB port",
                          "Non-standard baud rates up to 921.6 kbps are supported",
                          "COM port number can be reassigned to any port required"],
             "uses": ["synchronize your PDA, digital camera or cell phone", "program PLCs and routers",
                      "connect legacy GPS receivers"],
             "compat": "Windows 7, 8, 10, 11, Linux and macOS 10.x"},
            {"noun": "Bluetooth 5.3 Wireless Earbuds", "adj": ["IPX7 Waterproof", "40H Playtime", "Touch Control"],
             "specs": {"Battery": ["40 hours with case", "32 hours with case"], "Driver": ["10mm graphene", "13mm dynamic"],
                       "Charging": ["USB-C", "USB-C and wireless"]},
             "features": ["Pairs instantly with your phone after the first connection",
                          "Dual microphones with ENC keep calls clear",
                          "Low-latency mode for video and mobile games"],
             "uses": ["workouts at the gym", "commuting", "running outdoors"],
             "compat": "iOS and Android phones, tablets and laptops"},
            {"noun": "7-in-1 USB-C Hub", "adj": ["4K HDMI", "100W PD Pass-Through", "Aluminum Shell"],
             "specs": {"Ports": ["HDMI, 3x USB-A, SD, microSD, USB-C PD", "HDMI, 2x USB-A, SD, Ethernet, USB-C PD"],
                       "HDMI Output": ["4K at 30Hz", "4K at 60Hz"], "Data Speed": ["5Gbps", "10Gbps"]},
             "features": ["Expands a single USB-C port into seven connections",
                          "Supports 100W pass-through charging for your laptop",
                          "Plug and play with no drivers required"],
             "uses": ["home office setups", "presentations", "photo editing on the go"],
             "compat": "MacBook Pro, MacBook Air, Dell XPS, Surface Pro"},
            {"noun": "20000mAh Portable Power Bank", "adj": ["22.5W Fast Charging", "LED Display", "Slim"],
             "specs": {"Capacity": ["20000mAh", "10000mAh"], "Output": ["22.5W", "20W PD"],
                       "Weight": ["12.3 oz", "8.1 oz"]},
             "features": ["Charges a smartphone up to four times on a single charge",
                          "Digital display shows the remaining battery percentage",
                          "Multi-layer protection against overcharging and short circuits"],
             "uses": ["travel", "camping trips", "power outages"],
             "compat": "iPhone, Samsung Galaxy, Pixel, AirPods and tablets"},
            {"noun": "1080p HD Webcam", "adj": ["Dual Microphone", "Auto Light Correction", "Privacy Cover"],
             "specs": {"Resolution": ["1080p at 30fps", "1080p at 60fps"], "Field of View": ["90 degrees", "78 degrees"],
                       "Mount": ["monitor clip and tripod thread", "monitor clip"]},
             "features": ["Auto light correction keeps you visible in dim rooms",
                          "Noise-reducing microphones pick up your voice clearly",
                          "Sliding privacy cover blocks the lens when not in use"],
             "uses": ["video calls", "streaming", "online classes"],
             "compat": "Zoom, Teams, Skype, Windows and macOS"},
        ],
    },
    "Home & Kitchen": {
        "weight": 1.3,
        "brands": ["KitchenNest", "Hearthly", "CasaPrime", "BrewHaven", "Linenworth"],
        "keywords": ["air fryer", "non stick pan", "coffee maker", "knife set", "throw blanket",
                     "bed sheets queen", "food storage containers", "stand mixer", "kitchen gadgets",
                     "blackout curtains", "memory foam pillow"],
        "products": [
            {"noun": "Nonstick Ceramic Frying Pan", "adj": ["10 Inch", "PFOA Free", "Induction Compatible"],
             "specs": {"Diameter": ["10 inches", "12 inches"], "Coating": ["ceramic", "granite-stone"],
                       "Oven Safe": ["up to 450F", "up to 500F"]},
             "features": ["Food slides off the ceramic coating with little or no oil",
                          "Stay-cool handle stays comfortable while you cook",
                          "Even heat distribution with a thick aluminum core"],
             "uses": ["eggs and pancakes", "searing vegetables", "everyday cooking"],
             "compat": "gas, electric, ceramic and induction cooktops"},
            {"noun": "Glass Food Storage Containers Set", "adj": ["18 Piece", "Leakproof Lids", "BPA Free"],
             "specs": {"Pieces": ["18 (9 containers, 9 lids)", "24 (12 containers, 12 lids)"],
                       "Material": ["borosilicate glass", "tempered glass"], "Dishwasher Safe": ["yes", "yes, top rack"]},
             "features": ["Locking lids with silicone seals prevent leaks",
                          "Microwave, oven and freezer safe glass",
                          "Nests together to save cabinet space"],
             "uses": ["meal prep", "leftovers", "packing lunch"],
             "compat": "microwave, oven, freezer and dishwasher"},
            {"noun": "Programmable Drip Coffee Maker", "adj": ["12 Cup", "Auto Shut-Off", "Brew Strength Control"],
             "specs": {"Capacity": ["12 cups", "10 cups"], "Carafe": ["glass", "thermal stainless steel"],
                       "Power": ["900W", "1000W"]},
             "features": ["Program your brew up to 24 hours in advance",
                          "Pause and serve lets you pour a cup mid-brew",
                          "Reusable filter reduces paper waste"],
             "uses": ["busy mornings", "the office break room", "hosting guests"],
             "compat": "ground coffee and standard #4 cone filters"},
            {"noun": "Cotton Waffle Weave Throw Blanket", "adj": ["50x60 Inch", "Lightweight", "Machine Washable"],
             "specs": {"Size": ["50 x 60 inches", "60 x 80 inches"], "Material": ["100% cotton", "cotton blend"],
                       "Care": ["machine wash cold", "machine wash warm"]},
             "features": ["Breathable waffle weave keeps you cozy without overheating",
                          "Gets softer with every wash",
                          "Pre-shrunk to keep its shape"],
             "uses": ["the couch", "your bed", "reading nooks"],
             "compat": "sofas, beds and armchairs"},
            {"noun": "Stainless Steel Kitchen Knife Set", "adj": ["15 Piece", "Wooden Block", "Built-in Sharpener"],
             "specs": {"Pieces": ["15", "12"], "Blade": ["German high-carbon stainless steel", "Japanese stainless steel"],
                       "Handle": ["ergonomic triple-rivet", "pakkawood"]},
             "features": ["Precision-forged blades hold a sharp edge",
                          "The block has a built-in sharpener for every use",
                          "Full tang construction for balance and control"],
             "uses": ["slicing vegetables", "carving meat", "everyday food prep"],
             "compat": "home kitchens"},
        ],
    },
    "Automotive": {
        "weight": 1.1,
        "brands": ["AxleWorks", "RoadMark", "TorqueLine", "DriveSure"],
        "keywords": ["car phone mount", "dash cam", "seat covers", "car vacuum", "led headlight bulbs",
                     "floor mats", "jump starter", "tire inflator", "car air freshener", "brake pads"],
        "products": [
            {"noun": "Rear Wheel Bearing and Hub Assembly", "adj": ["FWD", "5 Lug", "ABS Sensor Cap"],
             "specs": {"Position": ["Rear"], "Lugs": ["5 bolt", "4 bolt"], "Flange Type": ["4-bolt square", "3-bolt triangle"]},
             "features": ["Pre-greased, sealed bearing ready to install",
                          "Built to meet or exceed OE specifications",
                          "Includes ABS sensor cap where applicable"],
             "uses": ["replacing a noisy or worn bearing", "restoring smooth wheel rotation"],
             "compat": "1996-2005 Toyota RAV4 (FWD, ABS models)",
             "years": (1996, 2005)},
            {"noun": "Ceramic Front Brake Pads Set", "adj": ["Low Dust", "Quiet Braking", "With Hardware"],
             "specs": {"Position": ["Front"], "Material": ["ceramic", "semi-metallic"], "Hardware": ["included", "not included"]},
             "features": ["Low-dust ceramic compound keeps wheels clean",
                          "Chamfered and slotted to reduce noise and vibration",
                          "Stable friction across a wide temperature range"],
             "uses": ["daily driving", "replacing worn pads"],
             "compat": "2012-2018 Ford Focus",
             "years": (2012, 2018)},
            {"noun": "4K Dash Cam Front and Rear", "adj": ["WiFi", "Night Vision", "Parking Mode"],
             "specs": {"Resolution": ["4K front + 1080p rear", "2K front + 1080p rear"], "Screen": ["3 inch IPS", "none"],
                       "Storage": ["up to 256GB microSD", "up to 128GB microSD"]},
             "features": ["Loop recording overwrites the oldest footage automatically",
                          "G-sensor locks footage during a collision",
                          "Wide dynamic range improves night recording"],
             "uses": ["recording your commute", "insurance claims", "parking lot monitoring"],
             "compat": "cars, SUVs and trucks with a 12V socket"},
            {"noun": "Portable Tire Inflator Air Compressor", "adj": ["150 PSI", "Digital Gauge", "Auto Shut-Off"],
             "specs": {"Max Pressure": ["150 PSI", "120 PSI"], "Power": ["12V car socket", "rechargeable battery"],
                       "Cable Length": ["10 ft", "12 ft"]},
             "features": ["Set the target pressure and it stops automatically",
                          "Built-in LED light for night use",
                          "Includes adapters for valves and inflatables"],
             "uses": ["car and truck tires", "bike tires and sports balls", "roadside emergencies"],
             "compat": "Schrader and Presta valves"},
        ],
    },
    "Clothing, Shoes & Jewelry": {
        "weight": 1.2,
        "brands": ["Thread & Oak", "Lumen Apparel", "Northstitch", "Velora"],
        "keywords": ["womens dresses", "mens hoodie", "running shoes", "sterling silver necklace",
                     "leggings", "graphic tee", "winter jacket", "crossbody bag", "sunglasses", "hoop earrings"],
        "products": [
            {"noun": "Electric Guitar Enamel Pin", "adj": ["Butterfly Clasp", "Polished Finish", "1.5 Inch"],
             "specs": {"Dimensions": ["1.5 x 0.75 inches", "1.25 x 0.6 inches"], "Material": ["hard enamel", "soft enamel"],
                       "Attachment": ["butterfly clasp", "rubber clutch"]},
             "features": ["Detailed depiction of an electric guitar",
                          "Secure clasp stays in place without damaging fabric",
                          "Polished finish for durability"],
             "uses": ["jackets, backpacks, hats and lanyards", "adding a musical touch to your outfit"],
             "compat": "denim, canvas and most fabrics"},
            {"noun": "Women's Linen Button-Down Shirt", "adj": ["Long Sleeve", "Relaxed Fit", "Breathable"],
             "specs": {"Material": ["100% linen", "linen-cotton blend"], "Fit": ["relaxed", "oversized"],
                       "Sizes": ["XS-XXL", "S-XL"]},
             "features": ["Breathable linen keeps you cool on warm days",
                          "Button-down front with a classic collar",
                          "Can be worn tucked, tied or open as a layer"],
             "uses": ["summer outings", "the office", "beach vacations"],
             "compat": "jeans, shorts and skirts"},
            {"noun": "Men's Lightweight Running Shoes", "adj": ["Breathable Mesh", "Non-Slip", "Cushioned"],
             "specs": {"Upper": ["knit mesh", "engineered mesh"], "Sole": ["rubber", "EVA foam"], "Sizes": ["7-14", "6.5-13"]},
             "features": ["Responsive foam midsole cushions every stride",
                          "Breathable knit upper keeps feet cool",
                          "Grippy rubber outsole for wet and dry surfaces"],
             "uses": ["road running", "the gym", "walking"],
             "compat": "standard and wide feet"},
            {"noun": "Sterling Silver Pendant Necklace", "adj": ["925 Silver", "Cubic Zirconia", "18 Inch Chain"],
             "specs": {"Metal": ["925 sterling silver", "14K gold plated sterling silver"], "Chain": ["18 inches", "20 inches"],
                       "Stone": ["cubic zirconia", "none"]},
             "features": ["Hypoallergenic and nickel free",
                          "Delicate cable chain with a lobster clasp",
                          "Arrives in a gift box"],
             "uses": ["everyday wear", "anniversaries", "formal events"],
             "compat": "sensitive skin"},
            {"noun": "Fleece Pullover Hoodie", "adj": ["Kangaroo Pocket", "Soft Brushed", "Unisex"],
             "specs": {"Material": ["80% cotton, 20% polyester", "100% polyester fleece"], "Fit": ["regular", "relaxed"],
                       "Sizes": ["S-3XL", "XS-XXL"]},
             "features": ["Brushed fleece interior for warmth",
                          "Ribbed cuffs and hem keep the shape",
                          "Double-lined hood with drawstring"],
             "uses": ["chilly evenings", "lounging", "layering in winter"],
             "compat": "machine wash cold"},
        ],
    },
    "Sports & Outdoors": {
        "weight": 1.0,
        "brands": ["TrailPeak", "IronCrest", "Summit & Co", "AquaRidge"],
        "keywords": ["yoga mat", "adjustable dumbbells", "camping tent", "water bottle", "resistance bands",
                     "hiking backpack", "fishing rod", "pickleball paddle", "sleeping bag", "jump rope"],
        "products": [
            {"noun": "Extra Thick Yoga Mat", "adj": ["1/2 Inch", "Non-Slip", "Carrying Strap"],
             "specs": {"Thickness": ["1/2 inch", "1/4 inch"], "Size": ["72 x 24 inches", "68 x 24 inches"],
                       "Material": ["NBR foam", "TPE"]},
             "features": ["Extra cushioning protects knees and joints",
                          "Textured surface prevents slipping",
                          "Includes a strap for easy carrying"],
             "uses": ["yoga", "pilates", "floor exercises"],
             "compat": "home and studio floors"},
            {"noun": "Adjustable Dumbbell Set", "adj": ["5-52.5 lb", "Quick Select Dial", "Space Saving"],
             "specs": {"Weight Range": ["5-52.5 lb", "10-50 lb"], "Increments": ["2.5 lb", "5 lb"],
                       "Includes": ["2 dumbbells and trays", "1 dumbbell and tray"]},
             "features": ["Turn the dial to change weight in seconds",
                          "Replaces 15 pairs of dumbbells",
                          "Durable molding around the plates for quieter workouts"],
             "uses": ["home gyms", "strength training", "full-body workouts"],
             "compat": "most weight benches"},
            {"noun": "4 Person Dome Camping Tent", "adj": ["Waterproof", "Easy Setup", "Rainfly"],
             "specs": {"Capacity": ["4 person", "6 person"], "Floor Size": ["9 x 7 ft", "10 x 9 ft"],
                       "Water Rating": ["2000mm", "3000mm"]},
             "features": ["Sets up in about 10 minutes with color-coded poles",
                          "Full rainfly with taped seams keeps you dry",
                          "Mesh roof panels for ventilation and stargazing"],
             "uses": ["family camping", "music festivals", "backyard campouts"],
             "compat": "three-season use"},
            {"noun": "Insulated Stainless Steel Water Bottle", "adj": ["32 oz", "Leak Proof", "Straw Lid"],
             "specs": {"Capacity": ["32 oz", "40 oz"], "Insulation": ["double-wall vacuum"],
                       "Keeps": ["cold 24 hours, hot 12 hours", "cold 36 hours, hot 18 hours"]},
             "features": ["Double-wall vacuum insulation keeps drinks cold all day",
                          "Leak-proof straw lid for one-handed sipping",
                          "Powder-coated finish resists sweat and scratches"],
             "uses": ["hiking", "the gym", "school and the office"],
             "compat": "standard cup holders"},
        ],
    },
    "Toys & Games": {
        "weight": 1.0,
        "brands": ["PlayForge", "Kidoodle", "BrickNest", "TinyTitan"],
        "keywords": ["building blocks", "board games for family", "stem toys", "remote control car",
                     "plush toy", "puzzle 1000 pieces", "toddler toys", "slime kit", "action figures", "card game"],
        "products": [
            {"noun": "Magnetic Building Tiles Set", "adj": ["100 Piece", "STEM", "Ages 3+"],
             "specs": {"Pieces": ["100", "60"], "Material": ["food-grade ABS plastic"], "Ages": ["3 and up"]},
             "features": ["Strong magnets snap tiles together securely",
                          "Builds 3D shapes, towers and vehicles",
                          "Rounded edges for safe play"],
             "uses": ["creative play", "learning shapes and colors", "classrooms"],
             "compat": "other magnetic tile brands"},
            {"noun": "1000 Piece Jigsaw Puzzle", "adj": ["Landscape", "Thick Pieces", "Poster Included"],
             "specs": {"Pieces": ["1000", "500"], "Finished Size": ["27 x 20 inches", "19 x 14 inches"],
                       "Material": ["recycled cardboard"]},
             "features": ["Precision-cut pieces fit snugly",
                          "Anti-glare finish",
                          "Includes a reference poster"],
             "uses": ["family game night", "relaxing", "rainy days"],
             "compat": "ages 12 and up"},
            {"noun": "Remote Control Monster Truck", "adj": ["1:16 Scale", "All Terrain", "2 Batteries"],
             "specs": {"Scale": ["1:16", "1:20"], "Speed": ["up to 15 mph", "up to 10 mph"], "Run Time": ["40 minutes with 2 batteries"]},
             "features": ["Shock-absorbing suspension handles bumps and jumps",
                          "2.4GHz remote lets several trucks race at once",
                          "Durable body survives crashes"],
             "uses": ["backyard racing", "the park", "birthday gifts for kids"],
             "compat": "rechargeable batteries included"},
            {"noun": "Strategy Board Game", "adj": ["2-5 Players", "60 Minutes", "Ages 10+"],
             "specs": {"Players": ["2-5", "2-4"], "Play Time": ["60 minutes", "45 minutes"], "Ages": ["10 and up"]},
             "features": ["Build settlements and trade resources to win",
                          "Modular board makes each game different",
                          "Easy to learn rules with deep strategy"],
             "uses": ["family game night", "parties", "game clubs"],
             "compat": "expansion packs sold separately"},
        ],
    },
    "Beauty & Personal Care": {
        "weight": 1.0,
        "brands": ["Glowra", "PureBotanic", "Silkline", "Dermalis"],
        "keywords": ["vitamin c serum", "hair dryer", "lip gloss", "makeup brushes", "retinol cream",
                     "hair straightener", "nail polish", "sunscreen spf 50", "electric toothbrush", "eyelash curler"],
        "products": [
            {"noun": "Vitamin C Face Serum", "adj": ["20%", "Hyaluronic Acid", "1 fl oz"],
             "specs": {"Size": ["1 fl oz", "2 fl oz"], "Key Ingredients": ["vitamin C, hyaluronic acid, vitamin E"],
                       "Skin Type": ["all skin types"]},
             "features": ["Brightens dull skin and evens tone",
                          "Lightweight formula absorbs quickly",
                          "Free of parabens and fragrance"],
             "uses": ["morning skincare routines", "under moisturizer and sunscreen"],
             "compat": "all skin types"},
            {"noun": "Ionic Hair Dryer", "adj": ["1875W", "Diffuser", "Fast Drying"],
             "specs": {"Power": ["1875W", "1600W"], "Heat Settings": ["3 heat, 2 speed"], "Attachments": ["concentrator and diffuser"]},
             "features": ["Negative ions reduce frizz and static",
                          "Cool shot button sets your style",
                          "Lightweight design reduces arm fatigue"],
             "uses": ["everyday styling", "curly hair", "travel"],
             "compat": "120V outlets"},
            {"noun": "Makeup Brush Set", "adj": ["14 Piece", "Synthetic Bristles", "Travel Case"],
             "specs": {"Pieces": ["14", "10"], "Bristles": ["synthetic, cruelty free"], "Case": ["vegan leather pouch", "none"]},
             "features": ["Soft dense bristles blend powder and liquid",
                          "Includes foundation, contour, eyeshadow and lip brushes",
                          "Shed-resistant construction"],
             "uses": ["foundation", "contouring", "eye makeup"],
             "compat": "powder, cream and liquid makeup"},
            {"noun": "Sonic Electric Toothbrush", "adj": ["5 Modes", "Smart Timer", "4 Brush Heads"],
             "specs": {"Modes": ["5", "3"], "Battery": ["30 days per charge", "21 days per charge"], "Heads": ["4 included", "2 included"]},
             "features": ["40,000 vibrations per minute remove plaque",
                          "Two-minute timer with 30-second pacer",
                          "Waterproof for use in the shower"],
             "uses": ["daily oral care", "sensitive gums", "travel"],
             "compat": "standard replacement heads"},
        ],
    },
    "Health & Household": {
        "weight": 0.9,
        "brands": ["WellSpring", "Homestead Basics", "VitaCore", "Clearwell"],
        "keywords": ["vitamin d3", "multivitamin", "laundry detergent", "paper towels", "blood pressure monitor",
                     "probiotics", "trash bags", "magnesium glycinate", "hand soap", "protein powder"],
        "products": [
            {"noun": "Digital Blood Pressure Monitor", "adj": ["Upper Arm", "Large Cuff", "2 User Memory"],
             "specs": {"Cuff Size": ["8.7-16.5 inches", "9-17 inches"], "Memory": ["2 x 120 readings", "2 x 60 readings"],
                       "Power": ["4 AA batteries or USB"]},
             "features": ["Detects irregular heartbeat during measurement",
                          "Large backlit display is easy to read",
                          "One-button operation"],
             "uses": ["home monitoring", "tracking readings for your doctor"],
             "compat": "adults"},
            {"noun": "Vitamin D3 5000 IU Softgels", "adj": ["360 Count", "Non-GMO", "Gluten Free"],
             "specs": {"Count": ["360 softgels", "180 softgels"], "Serving": ["1 softgel daily"], "Source": ["lanolin"]},
             "features": ["Supports bone, teeth and immune health",
                          "Easy-to-swallow softgels in olive oil",
                          "Third-party tested for purity"],
             "uses": ["daily supplementation", "winter months"],
             "compat": "adults"},
            {"noun": "Heavy Duty Trash Bags", "adj": ["13 Gallon", "120 Count", "Drawstring"],
             "specs": {"Capacity": ["13 gallon", "30 gallon"], "Count": ["120", "90"], "Thickness": ["0.9 mil", "1.2 mil"]},
             "features": ["Tear-resistant film handles heavy loads",
                          "Drawstring closes and carries easily",
                          "Odor control"],
             "uses": ["kitchen trash cans", "yard waste", "the garage"],
             "compat": "standard 13 gallon cans"},
            {"noun": "Concentrated Liquid Laundry Detergent", "adj": ["Free & Clear", "96 Loads", "HE Compatible"],
             "specs": {"Loads": ["96", "64"], "Size": ["100 fl oz", "64 fl oz"], "Scent": ["unscented", "fresh linen"]},
             "features": ["Removes tough stains in cold water",
                          "Free of dyes and perfumes",
                          "Works in all machines including HE"],
             "uses": ["everyday laundry", "baby clothes", "sensitive skin"],
             "compat": "standard and high-efficiency washers"},
        ],
    },
    "Musical Instruments": {
        "weight": 0.8,
        "brands": ["Resonar", "Fretline", "TonePilot", "Keystone Audio"],
        "keywords": ["acoustic guitar", "guitar strings", "ukulele", "digital piano", "guitar pedal",
                     "drum sticks", "studio microphone", "capo", "guitar amp", "midi keyboard"],
        "products": [
            {"noun": "Phosphor Bronze Acoustic Guitar Strings", "adj": ["Light Gauge", "12-53", "3 Pack"],
             "specs": {"Gauge": ["light 12-53", "extra light 10-47"], "Material": ["phosphor bronze", "80/20 bronze"],
                       "Pack": ["3 sets", "1 set"]},
             "features": ["Warm, bright tone with clear projection",
                          "Corrosion-resistant coating extends string life",
                          "Hex core for tuning stability"],
             "uses": ["dreadnought and concert guitars", "studio recording", "live gigs"],
             "compat": "6-string acoustic guitars"},
            {"noun": "Concert Ukulele Beginner Kit", "adj": ["23 Inch", "Mahogany", "Gig Bag"],
             "specs": {"Size": ["concert 23 inch", "soprano 21 inch"], "Top": ["mahogany", "spruce"],
                       "Includes": ["gig bag, tuner, strap, picks"]},
             "features": ["Mahogany body gives a warm, mellow tone",
                          "Aquila strings stay in tune",
                          "Clip-on tuner included"],
             "uses": ["beginners", "kids and adults", "campfire songs"],
             "compat": "standard GCEA tuning"},
            {"noun": "USB Condenser Microphone", "adj": ["Cardioid", "Plug and Play", "Shock Mount"],
             "specs": {"Polar Pattern": ["cardioid", "cardioid and omnidirectional"], "Sample Rate": ["192kHz/24bit", "48kHz/16bit"],
                       "Connection": ["USB-C", "USB-A"]},
             "features": ["Captures vocals and acoustic instruments in detail",
                          "Zero-latency headphone monitoring",
                          "Shock mount and pop filter included"],
             "uses": ["home recording", "podcasting", "voice-overs"],
             "compat": "Windows, macOS, GarageBand and most DAWs"},
            {"noun": "Overdrive Guitar Effects Pedal", "adj": ["True Bypass", "Aluminum Housing", "9V"],
             "specs": {"Controls": ["volume, tone, gain", "level, drive, tone"], "Power": ["9V DC adapter"],
                       "Bypass": ["true bypass"]},
             "features": ["Smooth, amp-like overdrive from clean boost to crunch",
                          "True bypass preserves your tone",
                          "Rugged metal housing for touring"],
             "uses": ["electric guitar", "bass", "pedalboards"],
             "compat": "standard 9V pedal power supplies"},
        ],
    },
    "Pet Supplies": {
        "weight": 0.9,
        "brands": ["PawHaven", "Furbright", "TailWise", "CritterCo"],
        "keywords": ["dog toys", "cat litter", "dog bed", "cat tree", "pet hair remover", "dog harness",
                     "dog treats", "fish tank", "automatic cat feeder", "puppy pads"],
        "products": [
            {"noun": "Orthopedic Dog Bed", "adj": ["Large", "Memory Foam", "Removable Cover"],
             "specs": {"Size": ["36 x 27 inches", "44 x 32 inches"], "Fill": ["memory foam", "egg-crate foam"],
                       "Cover": ["machine washable"]},
             "features": ["Memory foam relieves pressure on joints",
                          "Bolstered edges for dogs who like to lean",
                          "Non-skid bottom"],
             "uses": ["senior dogs", "large breeds", "crates"],
             "compat": "dogs up to 90 lb"},
            {"noun": "No-Pull Dog Harness", "adj": ["Reflective", "Adjustable", "Front Clip"],
             "specs": {"Sizes": ["XS-XL"], "Material": ["padded oxford nylon"], "Clips": ["front and back"]},
             "features": ["Front clip discourages pulling",
                          "Reflective strips for night walks",
                          "Padded chest plate prevents chafing"],
             "uses": ["daily walks", "training", "hiking with your dog"],
             "compat": "standard leashes"},
            {"noun": "Multi-Level Cat Tree", "adj": ["54 Inch", "Sisal Posts", "Condo"],
             "specs": {"Height": ["54 inches", "68 inches"], "Posts": ["natural sisal"], "Features": ["condo, hammock, 2 perches"]},
             "features": ["Sisal-wrapped posts satisfy scratching instincts",
                          "Cozy condo for napping",
                          "Wide base for stability"],
             "uses": ["indoor cats", "multi-cat homes"],
             "compat": "cats up to 20 lb"},
            {"noun": "Clumping Cat Litter", "adj": ["Unscented", "40 lb", "Low Dust"],
             "specs": {"Weight": ["40 lb", "25 lb"], "Type": ["bentonite clay"], "Scent": ["unscented", "lavender"]},
             "features": ["Forms tight clumps for easy scooping",
                          "99% dust free",
                          "Locks in odors for 10 days"],
             "uses": ["multi-cat households", "automatic litter boxes"],
             "compat": "standard and self-cleaning litter boxes"},
        ],
    },
    "Office Products": {
        "weight": 0.8,
        "brands": ["Deskwise", "Inkhaven", "Paperline", "Ledgerly"],
        "keywords": ["gel pens", "sticky notes", "desk organizer", "printer paper", "label maker",
                     "planner 2025", "highlighters", "file folders", "whiteboard", "stapler"],
        "products": [
            {"noun": "Retractable Gel Pens", "adj": ["0.7mm", "12 Pack", "Quick Dry"],
             "specs": {"Point": ["0.7mm", "0.5mm"], "Count": ["12", "24"], "Ink": ["black", "assorted colors"]},
             "features": ["Quick-drying ink prevents smudges",
                          "Comfort grip for long writing sessions",
                          "Retractable tip with pocket clip"],
             "uses": ["note taking", "journaling", "the office"],
             "compat": "refills sold separately"},
            {"noun": "Bluetooth Label Maker", "adj": ["Portable", "Rechargeable", "With Tape"],
             "specs": {"Connection": ["Bluetooth app"], "Tape Width": ["12mm", "6-12mm"], "Battery": ["1200mAh rechargeable"]},
             "features": ["Design labels from your phone with dozens of templates",
                          "Thermal printing needs no ink",
                          "Water and oil resistant labels"],
             "uses": ["home organization", "file folders", "the pantry and garage"],
             "compat": "iOS and Android app"},
            {"noun": "Mesh Desk Organizer", "adj": ["5 Compartment", "Drawer", "Black"],
             "specs": {"Compartments": ["5 plus drawer", "6"], "Material": ["powder-coated steel mesh"],
                       "Size": ["13 x 11 x 8 inches"]},
             "features": ["Keeps files, pens and supplies within reach",
                          "Sliding drawer for small items",
                          "Sturdy steel mesh resists bending"],
             "uses": ["home offices", "classrooms", "reception desks"],
             "compat": "letter-size documents"},
            {"noun": "Copy Paper", "adj": ["8.5 x 11", "20 lb", "10 Ream Case"],
             "specs": {"Size": ["8.5 x 11 inches"], "Weight": ["20 lb", "24 lb"], "Brightness": ["92", "96"]},
             "features": ["Jam-free performance in printers and copiers",
                          "Bright white for crisp text",
                          "Acid free for archival storage"],
             "uses": ["everyday printing", "copying", "school projects"],
             "compat": "laser and inkjet printers"},
        ],
    },
    "Tools & Home Improvement": {
        "weight": 1.0,
        "brands": ["Boltmaster", "GritLine", "Fenwick Tools", "ProBench"],
        "keywords": ["cordless drill", "tool set", "led shop light", "smart plug", "tape measure",
                     "impact driver", "work gloves", "ring doorbell", "faucet", "ladder"],
        "products": [
            {"noun": "20V Cordless Drill Driver Kit", "adj": ["2 Batteries", "1/2 Inch Chuck", "LED Light"],
             "specs": {"Voltage": ["20V max"], "Torque": ["350 in-lbs", "530 in-lbs"], "Includes": ["2 batteries, charger, bag"]},
             "features": ["Two-speed gearbox for drilling and driving",
                          "Built-in LED lights up dark work areas",
                          "Compact design fits tight spaces"],
             "uses": ["assembling furniture", "drilling wood and metal", "home repairs"],
             "compat": "20V max battery platform"},
            {"noun": "Mechanics Tool Set", "adj": ["216 Piece", "SAE and Metric", "Carrying Case"],
             "specs": {"Pieces": ["216", "145"], "Drive Sizes": ["1/4, 3/8, 1/2 inch"], "Material": ["chrome vanadium steel"]},
             "features": ["72-tooth ratchets work in tight spaces",
                          "Laser-etched sizes are easy to read",
                          "Blow-molded case keeps every piece in place"],
             "uses": ["auto repair", "household fixes", "bike maintenance"],
             "compat": "SAE and metric fasteners"},
            {"noun": "LED Shop Light", "adj": ["4 FT", "5000K", "Linkable"],
             "specs": {"Length": ["4 ft", "2 ft"], "Brightness": ["5000 lumens", "4400 lumens"], "Color": ["5000K daylight"]},
             "features": ["Link up to 8 fixtures with included cables",
                          "Flicker-free daylight output",
                          "Hanging or flush mount"],
             "uses": ["garages", "workshops", "basements"],
             "compat": "standard 120V outlets"},
            {"noun": "Smart Plug", "adj": ["WiFi", "4 Pack", "Works with Alexa"],
             "specs": {"Connection": ["2.4GHz WiFi"], "Max Load": ["15A", "10A"], "Count": ["4", "2"]},
             "features": ["Schedule lamps and appliances from your phone",
                          "Voice control with Alexa and Google Assistant",
                          "No hub required"],
             "uses": ["lamps", "fans", "holiday lights"],
             "compat": "Alexa, Google Assistant and SmartThings"},
        ],
    },
}

# --------------------------------------------------------------------------------------------
# Extra products. "launch" = first date the product can be listed; late launches appear only in
# val/test (time split), so the classifier must generalise to products it never saw in train.
EXTRA_PRODUCTS = {
    "Electronics": [
        {"noun": "Mechanical Gaming Keyboard", "adj": ["RGB Backlit", "Hot-Swappable", "TKL"],
         "specs": {"Switches": ["red linear", "brown tactile"], "Layout": ["87 keys", "104 keys"], "Connection": ["USB-C wired", "2.4GHz wireless"]},
         "features": ["Hot-swappable sockets let you change switches without soldering", "Per-key RGB lighting with 18 effects", "Double-shot PBT keycaps resist shine"],
         "uses": ["PC gaming", "typing all day", "streaming setups"], "compat": "Windows, macOS and Linux"},
        {"noun": "Smart Watch Fitness Tracker", "adj": ["AMOLED", "Heart Rate", "GPS"], "launch": "2025-07-01",
         "specs": {"Display": ["1.43 inch AMOLED", "1.32 inch LCD"], "Battery": ["14 days", "10 days"], "Water Rating": ["5ATM", "IP68"]},
         "features": ["Tracks heart rate, sleep and blood oxygen around the clock", "Built-in GPS maps runs without your phone", "Shows calls and app notifications on your wrist"],
         "uses": ["fitness tracking", "running", "sleep monitoring"], "compat": "iOS and Android phones"},
    ],
    "Home & Kitchen": [
        {"noun": "Digital Air Fryer", "adj": ["6 Quart", "8 Presets", "Dishwasher Safe Basket"],
         "specs": {"Capacity": ["6 quarts", "4 quarts"], "Power": ["1700W", "1500W"], "Temperature": ["180-400F"]},
         "features": ["Crisps food with up to 95% less oil than deep frying", "One-touch presets for fries, chicken and fish", "Nonstick basket is dishwasher safe"],
         "uses": ["quick weeknight dinners", "reheating leftovers", "frozen snacks"], "compat": "standard 120V outlets"},
        {"noun": "Bamboo Bed Sheet Set", "adj": ["Queen", "Cooling", "Deep Pocket"], "launch": "2025-07-01",
         "specs": {"Size": ["queen", "king"], "Material": ["100% viscose from bamboo", "bamboo-cotton blend"], "Pocket Depth": ["16 inches"]},
         "features": ["Breathable bamboo fabric sleeps cool all night", "Deep pockets fit mattresses up to 16 inches", "Silky feel that softens with washing"],
         "uses": ["hot sleepers", "guest rooms", "everyday bedding"], "compat": "standard queen mattresses"},
    ],
    "Automotive": [
        {"noun": "LED Headlight Bulbs", "adj": ["H11", "6500K", "Plug and Play"],
         "specs": {"Bulb Size": ["H11", "9005", "H4"], "Color": ["6500K cool white"], "Brightness": ["12000 lumens per pair"]},
         "features": ["Brighter than halogen with a clean beam pattern", "Built-in fan keeps the chip cool", "Installs in minutes with no adapters"],
         "uses": ["night driving", "replacing dim halogen bulbs"], "compat": "most cars, trucks and SUVs with H11 sockets"},
        {"noun": "Car Jump Starter Pack", "adj": ["2000A", "12V", "USB Power Bank"], "launch": "2025-07-01",
         "specs": {"Peak Current": ["2000A", "1500A"], "Engines": ["up to 8.0L gas, 6.5L diesel"], "Ports": ["USB-C, USB-A"]},
         "features": ["Starts a dead battery in seconds without another car", "Smart clamps protect against reverse polarity", "Doubles as a power bank and flashlight"],
         "uses": ["roadside emergencies", "cold winter mornings"], "compat": "12V vehicles, boats and motorcycles"},
    ],
    "Clothing, Shoes & Jewelry": [
        {"noun": "Women's High Waist Leggings", "adj": ["Squat Proof", "Side Pockets", "Buttery Soft"],
         "specs": {"Material": ["75% nylon, 25% spandex"], "Inseam": ["25 inches", "28 inches"], "Sizes": ["XS-XXL"]},
         "features": ["High waistband stays put during workouts", "Opaque, squat-proof fabric", "Side pockets hold a phone"],
         "uses": ["yoga class", "running errands", "lounging at home"], "compat": "machine wash cold"},
        {"noun": "Leather Crossbody Bag", "adj": ["Adjustable Strap", "RFID Lined", "Small"], "launch": "2025-07-01",
         "specs": {"Material": ["genuine leather", "vegan leather"], "Size": ["9 x 6 x 2 inches"], "Strap": ["adjustable 22-52 inches"]},
         "features": ["Slim profile holds a phone, cards and keys", "RFID-blocking lining protects cards", "Zip closure with an inner slip pocket"],
         "uses": ["travel", "concerts", "everyday errands"], "compat": "most smartphones"},
    ],
    "Sports & Outdoors": [
        {"noun": "Resistance Bands Set", "adj": ["5 Levels", "Door Anchor", "Handles"],
         "specs": {"Resistance": ["10-50 lb per band"], "Includes": ["5 bands, handles, ankle straps, door anchor"], "Material": ["natural latex"]},
         "features": ["Stack bands up to 150 lb of resistance", "Door anchor turns any door into a cable station", "Packs into a small travel bag"],
         "uses": ["home workouts", "physical therapy", "travel fitness"], "compat": "standard doors"},
        {"noun": "Pickleball Paddle Set", "adj": ["Graphite Face", "2 Paddles", "4 Balls"], "launch": "2025-07-01",
         "specs": {"Face": ["graphite", "carbon fiber"], "Weight": ["7.8 oz", "8.2 oz"], "Includes": ["2 paddles, 4 balls, carry bag"]},
         "features": ["Honeycomb polymer core absorbs shock", "Textured face adds spin", "Cushioned grip reduces fatigue"],
         "uses": ["beginners and intermediate players", "indoor and outdoor courts"], "compat": "USAPA approved play"},
    ],
    "Toys & Games": [
        {"noun": "Plush Stuffed Animal", "adj": ["12 Inch", "Super Soft", "Dinosaur"],
         "specs": {"Height": ["12 inches", "16 inches"], "Fill": ["polyester fiber"], "Ages": ["0 and up"]},
         "features": ["Super soft fabric for cuddling", "Embroidered eyes are safe for babies", "Surface washable"],
         "uses": ["bedtime", "baby showers", "kids' rooms"], "compat": "ages 0 and up"},
        {"noun": "Kids Science Experiment Kit", "adj": ["60 Experiments", "STEM", "Ages 8+"], "launch": "2025-07-01",
         "specs": {"Experiments": ["60", "40"], "Includes": ["test tubes, goggles, lab guide"], "Ages": ["8 and up"]},
         "features": ["Grow crystals, build volcanoes and make slime", "Illustrated guide explains the science", "Safety goggles included"],
         "uses": ["homeschool", "rainy days", "science fairs"], "compat": "adult supervision recommended"},
    ],
    "Beauty & Personal Care": [
        {"noun": "Ceramic Hair Straightener", "adj": ["1 Inch", "Adjustable Heat", "Dual Voltage"],
         "specs": {"Plate": ["1 inch ceramic tourmaline"], "Heat": ["250-450F"], "Voltage": ["dual 110-240V"]},
         "features": ["Heats up in 30 seconds", "Floating plates glide without snagging", "Auto shut-off after 60 minutes"],
         "uses": ["sleek straight styles", "beach waves", "travel"], "compat": "all hair types"},
        {"noun": "Mineral Sunscreen SPF 50", "adj": ["Zinc Oxide", "Reef Safe", "3 fl oz"], "launch": "2025-07-01",
         "specs": {"SPF": ["50", "30"], "Active Ingredient": ["zinc oxide 20%"], "Size": ["3 fl oz"]},
         "features": ["Broad spectrum UVA and UVB protection", "Water resistant for 80 minutes", "Leaves no white cast"],
         "uses": ["beach days", "daily face and body protection", "sensitive skin"], "compat": "all skin types"},
    ],
    "Health & Household": [
        {"noun": "Daily Probiotic Capsules", "adj": ["50 Billion CFU", "60 Count", "Shelf Stable"],
         "specs": {"CFU": ["50 billion", "30 billion"], "Count": ["60 capsules", "30 capsules"], "Strains": ["10 strains"]},
         "features": ["Supports digestive and immune health", "Delayed-release capsules survive stomach acid", "No refrigeration needed"],
         "uses": ["daily gut health", "travel"], "compat": "adults"},
        {"noun": "Ultra Soft Paper Towels", "adj": ["12 Double Rolls", "Select-A-Size", "2 Ply"], "launch": "2025-07-01",
         "specs": {"Rolls": ["12 double rolls", "6 double rolls"], "Ply": ["2-ply"], "Sheets": ["110 per roll"]},
         "features": ["Absorbs big spills fast", "Select-a-size sheets reduce waste", "Strong when wet"],
         "uses": ["kitchen spills", "cleaning", "the garage"], "compat": "standard holders"},
    ],
    "Musical Instruments": [
        {"noun": "88-Key Digital Piano", "adj": ["Weighted Keys", "Sustain Pedal", "Bluetooth MIDI"],
         "specs": {"Keys": ["88 hammer-action", "61 semi-weighted"], "Polyphony": ["128 notes"], "Speakers": ["2 x 20W"]},
         "features": ["Hammer-action keys feel like an acoustic piano", "Sustain pedal and music rest included", "Bluetooth MIDI connects to learning apps"],
         "uses": ["beginner lessons", "home practice", "recording"], "compat": "headphones and MIDI apps"},
        {"noun": "Hickory Drum Sticks", "adj": ["5A", "Wood Tip", "4 Pairs"], "launch": "2025-07-01",
         "specs": {"Size": ["5A", "7A"], "Wood": ["American hickory"], "Tip": ["wood", "nylon"]},
         "features": ["Balanced weight for control", "Hickory absorbs shock", "Pairs matched for weight and pitch"],
         "uses": ["rock and jazz", "practice pads", "live shows"], "compat": "acoustic and electronic drum kits"},
    ],
    "Pet Supplies": [
        {"noun": "Automatic Cat Feeder", "adj": ["4L", "App Control", "Voice Recorder"],
         "specs": {"Capacity": ["4 liters", "6 liters"], "Meals": ["up to 10 per day"], "Power": ["adapter plus battery backup"]},
         "features": ["Schedule meals and portions from your phone", "Battery backup keeps feeding during outages", "Record a voice call for mealtime"],
         "uses": ["busy owners", "weekend trips", "portion control"], "compat": "dry kibble"},
        {"noun": "Freeze-Dried Dog Treats", "adj": ["Single Ingredient", "Chicken", "8 oz"], "launch": "2025-07-01",
         "specs": {"Ingredient": ["100% chicken breast", "100% beef liver"], "Size": ["8 oz", "4 oz"], "Origin": ["made in USA"]},
         "features": ["Single ingredient with no fillers", "High protein training reward", "Easy to break into small pieces"],
         "uses": ["training", "picky eaters", "dogs with allergies"], "compat": "dogs of all sizes"},
    ],
    "Office Products": [
        {"noun": "Undated Weekly Planner", "adj": ["A5", "Hardcover", "Monthly Tabs"],
         "specs": {"Size": ["A5", "B5"], "Pages": ["160 pages"], "Paper": ["100gsm"]},
         "features": ["Weekly and monthly layouts with goal pages", "Thick paper stops ink bleed", "Elastic closure and pen loop"],
         "uses": ["work schedules", "students", "goal tracking"], "compat": "gel and fountain pens"},
        {"noun": "Magnetic Dry Erase Whiteboard", "adj": ["36 x 24", "Aluminum Frame", "Marker Tray"], "launch": "2025-07-01",
         "specs": {"Size": ["36 x 24 inches", "48 x 36 inches"], "Surface": ["magnetic lacquered steel"], "Frame": ["aluminum"]},
         "features": ["Wipes clean without ghosting", "Magnetic surface holds notes", "Includes markers, eraser and magnets"],
         "uses": ["home offices", "classrooms", "meeting rooms"], "compat": "standard dry erase markers"},
    ],
    "Tools & Home Improvement": [
        {"noun": "25 Ft Tape Measure", "adj": ["Magnetic Hook", "Auto Lock", "Shock Absorbent"],
         "specs": {"Length": ["25 ft", "16 ft"], "Blade Width": ["1 inch"], "Markings": ["SAE and metric"]},
         "features": ["Magnetic hook grabs steel studs", "Auto-lock holds the blade in place", "Rubber case survives drops"],
         "uses": ["framing", "DIY projects", "measuring furniture"], "compat": "job sites"},
        {"noun": "Video Doorbell Camera", "adj": ["2K", "Wireless", "Night Vision"], "launch": "2025-07-01",
         "specs": {"Resolution": ["2K", "1080p"], "Power": ["rechargeable battery or wired"], "Storage": ["local microSD or cloud"]},
         "features": ["See and talk to visitors from your phone", "Motion alerts with person detection", "Color night vision"],
         "uses": ["front doors", "package monitoring", "home security"], "compat": "Alexa and Google Assistant"},
    ],
}
for _c, _ps in EXTRA_PRODUCTS.items():
    CATS[_c]["products"].extend(_ps)

# Brands that sell across categories (like marketplace "basics" lines): no category signal.
SHARED_BRANDS = ["Everyday Co", "Primo Goods", "Zentrix", "Nuvio", "Kaimo", "Brightly", "HomeLine Basics", "Ozzo"]
MODEL_PREFIX = ["Pro", "Max", "Nova", "X", "Neo", "Ultra", "Lite", "S", "Air", "Edge"]
COMPETING_RATE = 0.8  # overwritten from config in main()
COLORS = ["Black", "White", "Grey", "Navy Blue", "Rose Gold", "Silver", "Green", "Beige"]

GIFT_SPAM = ["gift for men", "gift for women", "gifts for dad", "gifts for mom", "christmas gifts",
             "birthday gift", "stocking stuffers", "for teens boys girls kids", "best seller",
             "top rated", "fathers day", "mothers day", "valentines day gift", "white elephant gift"]
TAG_LABELS = ["Tags:", "Keywords:", "Search Terms:", "Related Searches:", "Also Search For:"]
LIST_LEADS = ["Also great for:", "Perfect for:", "Compatible items:", "You may also like:", ""]
# Seasonal "trending" categories: stuffers copy what is hot that quarter (drift for the time split).
TRENDING = {1: ["Health & Household", "Sports & Outdoors"], 2: ["Sports & Outdoors", "Beauty & Personal Care"],
            3: ["Electronics", "Office Products"], 4: ["Toys & Games", "Electronics"]}


# --------------------------------------------------------------------------------------------
class Doc:
    """String builder that records char spans for labelled pieces."""

    def __init__(self):
        self.buf: list[str] = []
        self.pos = 0
        self.spans: list[list] = []

    def add(self, text: str, kind: str | None = None):
        if kind and text.strip():
            lead = len(text) - len(text.lstrip())
            trail = len(text) - len(text.rstrip())
            self.spans.append([self.pos + lead, self.pos + len(text) - trail, kind])
        self.buf.append(text)
        self.pos += len(text)

    def sentence_with_inline(self, sentence: str, inserts: list[str]):
        """Write a sentence, splicing junk phrases between its words."""
        ws = sentence.split()
        slots = sorted(random.sample(range(1, len(ws) + 1), k=min(len(inserts), len(ws))))
        j = 0
        for i, w in enumerate(ws):
            self.add(("" if i == 0 else " ") + w)
            while j < len(slots) and slots[j] == i + 1:
                self.add(" ")
                self.add(inserts[j], "injected")
                j += 1

    @property
    def text(self) -> str:
        return "".join(self.buf)


def pick(xs):
    return random.choice(xs)


# Competing categories: the ones a product could plausibly be confused with. Stuffers copy these
# terms because they share shoppers, which is what makes the padding misleading.
COMPETING = {
    "Electronics": ["Office Products", "Musical Instruments", "Tools & Home Improvement"],
    "Home & Kitchen": ["Tools & Home Improvement", "Health & Household", "Pet Supplies"],
    "Automotive": ["Tools & Home Improvement", "Electronics"],
    "Clothing, Shoes & Jewelry": ["Sports & Outdoors", "Beauty & Personal Care"],
    "Sports & Outdoors": ["Clothing, Shoes & Jewelry", "Health & Household", "Toys & Games"],
    "Toys & Games": ["Electronics", "Sports & Outdoors", "Office Products"],
    "Beauty & Personal Care": ["Health & Household", "Clothing, Shoes & Jewelry"],
    "Health & Household": ["Beauty & Personal Care", "Home & Kitchen", "Sports & Outdoors"],
    "Musical Instruments": ["Electronics", "Toys & Games"],
    "Pet Supplies": ["Home & Kitchen", "Toys & Games", "Health & Household"],
    "Office Products": ["Electronics", "Home & Kitchen", "Toys & Games"],
    "Tools & Home Improvement": ["Automotive", "Home & Kitchen", "Electronics"],
}
# Category-level terms ("kitchen essentials") that claim the listing belongs to another category.
CAT_TERMS = {
    "Electronics": ["electronics", "tech gadgets", "phone accessories", "computer accessories", "smart home devices", "audio electronics"],
    "Home & Kitchen": ["kitchen essentials", "home decor", "cookware", "kitchen gadgets", "bedding", "home and kitchen"],
    "Automotive": ["car accessories", "auto parts", "truck accessories", "car care", "automotive replacement parts"],
    "Clothing, Shoes & Jewelry": ["womens fashion", "mens clothing", "fashion accessories", "jewelry", "athletic apparel", "shoes"],
    "Sports & Outdoors": ["fitness equipment", "outdoor gear", "camping gear", "gym accessories", "exercise equipment"],
    "Toys & Games": ["toys for kids", "educational toys", "kids gifts", "games for family", "toys and games"],
    "Beauty & Personal Care": ["skincare", "beauty products", "hair care", "makeup", "personal care", "self care"],
    "Health & Household": ["vitamins and supplements", "household essentials", "cleaning supplies", "health care", "wellness"],
    "Musical Instruments": ["musical instruments", "music gear", "guitar accessories", "recording equipment", "studio gear"],
    "Pet Supplies": ["pet supplies", "dog supplies", "cat supplies", "pet accessories", "pet care"],
    "Office Products": ["office supplies", "school supplies", "stationery", "desk accessories", "office essentials"],
    "Tools & Home Improvement": ["power tools", "home improvement", "hardware", "diy tools", "smart home security", "lighting"],
}


def pick_sources(cat: str, quarter: int, competing_rate: float = 0.8) -> list[str]:
    """One or two source categories a stuffer copies from.

    Usually the product's competing categories; otherwise the quarter's trending ones.
    """
    if random.random() < competing_rate:
        comp = COMPETING[cat]
        return random.sample(comp, k=min(random.choice([1, 1, 2]), len(comp)))
    others = [c for c in CATS if c != cat]
    w = np.array([4.0 if c in TRENDING[quarter] else 1.0 for c in others])
    k = random.choice([1, 1, 2])
    return list(np.random.choice(others, size=k, replace=False, p=w / w.sum()))


def foreign_keywords(cat: str, quarter: int, n: int, sources: list[str] | None = None) -> list[str]:
    """Sample keywords from other categories (from `sources` if given, else picked here)."""
    sources = sources or pick_sources(cat, quarter)
    out = []
    for _ in range(n):
        c = pick(sources)
        pool = (CATS[c]["keywords"] + [p["noun"].lower() for p in CATS[c]["products"]]
                + CAT_TERMS[c] * 2)  # category terms weighted up
        out.append(pick(pool))
    return list(dict.fromkeys(out))  # dedupe, keep order


def model_name() -> str:
    return f"{pick(MODEL_PREFIX)} {random.choice(['', 'X', 'S'])}{random.randint(2, 900)}".replace("  ", " ")


def make_vague_title(prod: dict, brand: str) -> str:
    """Title that does not name the product: the description is needed to classify it."""
    m = model_name()
    style = random.random()
    if style < 0.3:
        return f"{brand} {m} – {pick(COLORS)}"
    if style < 0.55:
        return f"{brand} {m} {pick(['Edition', 'Series', 'Collection', 'Kit'])}, {pick(COLORS)}"
    if style < 0.8:
        return f"{m} by {brand} ({pick(['1 Pack', '2 Pack', 'New Version', '2025 Model'])})"
    return f"{brand} {pick(prod['adj'])} {m}"


def make_title(cat: str, prod: dict, brand: str) -> str:
    adj = random.sample(prod["adj"], k=random.randint(1, len(prod["adj"])))
    noun = prod["noun"]
    style = random.random()
    if "years" in prod and style < 0.6:
        y0, y1 = prod["years"]
        yrs = " ".join(str(y) for y in range(y0 + 1, y1))
        return f"{brand} - {' '.join(adj)} {noun} for {prod['compat']} | {noun} {yrs} Replacement"
    if style < 0.35:
        return f"{brand} {noun} – {', '.join(adj)} for {pick(prod['uses']).title()}"
    if style < 0.65:
        return f"{brand} {' '.join(adj)} {noun}, Compatible with {prod['compat']}"
    if style < 0.85:
        return f"{noun} by {brand} - {' | '.join(adj)}"
    return f"{brand} {noun} ({', '.join(adj)})"


def write_intro(doc: Doc, brand: str, prod: dict, inline: list[str]):
    s = pick([f"Introducing the {brand} {prod['noun']}, built for {pick(prod['uses'])}.",
              f"The {brand} {prod['noun']} is designed for {pick(prod['uses'])} and everyday reliability.",
              f"Upgrade to the {prod['noun']} from {brand}, ideal for {pick(prod['uses'])}."])
    if inline:
        doc.sentence_with_inline(s, inline)
    else:
        doc.add(s)


def write_feature(doc: Doc, f: str, inline: list[str]):
    f = f + "."
    if inline:
        doc.sentence_with_inline(f, inline)
    else:
        doc.add(f)


def boilerplate(doc: Doc, cat: str, brand: str):
    lines = ", ".join(random.sample([p["noun"] for p in CATS[cat]["products"]], k=min(3, len(CATS[cat]["products"]))))
    txt = (f"{brand} is a leading retailer and distributor in {cat.lower()}. We are committed to first-class "
           f"products and outstanding customer service at an incredible value. Our rapidly expanding product line "
           f"includes {lines} and more. With over {random.randint(5, 35)} years of experience, millions of customers "
           f"rely on {brand}.")
    doc.add(txt, "boilerplate")


def junk_block(doc: Doc, kind: str, kws: list[str], html_style: str):
    """Append an end-of-text keyword list / tags block. Everything inside is junk."""
    if kind == "tags":
        label = pick(TAG_LABELS)
        body = pick([", ", " | ", " , ", "; "]).join(kws)
        if html_style == "plain":
            doc.add(" ")
            doc.add(f"{label} {body}", "injected")
        else:
            doc.add(" <p>")
            doc.add(f"<b>{label}</b> {body}", "injected")
            doc.add("</p>")
    elif kind == "end_list":
        lead = pick(LIST_LEADS)
        sep = pick([", ", " | ", " ", " / "])  # bare space = no separator at all, hardest case
        body = (lead + " " if lead else "") + sep.join(kws)
        if html_style == "plain":
            doc.add(" ")
            doc.add(body, "injected")
        else:
            doc.add(" <p>")
            doc.add(body, "injected")
            doc.add("</p>")
    elif kind == "category_claim":
        src_terms = [k for k in kws if any(k in v for v in CAT_TERMS.values())] or kws
        body = (f"{pick(['Shop more in', 'Best seller in', 'Top pick in', 'Also in'])} {pick(src_terms).title()}: "
                + ", ".join(kws))
        doc.add(" <p>" if html_style != "plain" else " ")
        doc.add(body, "injected")
        doc.add("</p>" if html_style != "plain" else "")
    elif kind == "repeat":
        kw = kws[0]
        body = " ".join(pick([kw, f"best {kw}", f"{kw} cheap", f"{kw} sale", f"new {kw}"]) for _ in range(random.randint(3, 6)))
        doc.add(" ")
        doc.add(body, "injected")


def build_desc(cat: str, prod: dict, brand: str, stuff: list[str], quarter: int) -> tuple[str, list]:
    doc = Doc()
    heavy = "heavy" in stuff
    sources = pick_sources(cat, quarter, COMPETING_RATE)  # one coherent source per listing
    html_style = random.choices(["h2", "kit", "br", "plain"], weights=[0.35, 0.25, 0.25, 0.15])[0]
    n_inline = (random.randint(6, 14) if heavy else random.randint(2, 5)) if "inline" in stuff else 0
    inline_kws = foreign_keywords(cat, quarter, n_inline, sources) if n_inline else []
    # distribute inline junk across intro + features
    feats = random.sample(prod["features"], k=random.randint(2, len(prod["features"])))
    buckets = [[] for _ in range(1 + len(feats))]
    for kw in inline_kws:
        buckets[random.randrange(len(buckets))].append(kw)
    spec_items = [(k, pick(v)) for k, v in prod["specs"].items()]
    use_line = (f"Perfect for {pick(prod['uses'])}, this {prod['noun'].lower()} works with {prod['compat']}.")

    if html_style == "h2":
        doc.add(f"<h2>{brand} {prod['noun']}</h2> <p>")
        write_intro(doc, brand, prod, buckets[0])
        doc.add("</p> <h3>Product Details:</h3> ")
        for k, v in spec_items:
            doc.add(f"<p><strong>{k}</strong>: {v}</p> ")
        for f, b in zip(feats, buckets[1:]):
            doc.add("<p>")
            write_feature(doc, f, b)
            doc.add("</p> ")
        doc.add(f"<p>{use_line}</p>")
    elif html_style == "kit":
        doc.add(f"<p><b>Kit Includes:</b></p> <ul> <li>1x {prod['noun']}</li> </ul> <p><b>Specifications:</b></p> <ul> ")
        for k, v in spec_items:
            doc.add(f"<li>{k}: {v}</li> ")
        doc.add(f"</ul> <p><b>Fitment / Compatibility:</b></p> <ul> <li>{prod['compat']}</li> </ul> <p><b>Features:</b></p> <ul> ")
        for f, b in zip(feats, buckets[1:]):
            doc.add("<li>")
            write_feature(doc, f, b)
            doc.add("</li> ")
        doc.add("</ul> <p><b>Introduction:</b></p> <p>")
        write_intro(doc, brand, prod, buckets[0])
        doc.add("</p>")
    elif html_style == "br":
        hb = '<b style="color:#e94900;">'
        doc.add(f"{hb}Introduction:</b> <br> ")
        write_intro(doc, brand, prod, buckets[0])
        doc.add(f" {use_line} <br> <br> {hb}Product Details:</b> <br> ")
        for f, b in zip(feats, buckets[1:]):
            write_feature(doc, f, b)
            doc.add(" <br> ")
        doc.add(f"<br> {hb}Specifications:</b> <br> ")
        for k, v in spec_items:
            doc.add(f"{k}: {v} <br> ")
        doc.add(f"<br> {hb}Package Contents:</b> <br> {prod['noun']} <br> User Guide")
    else:  # plain text
        write_intro(doc, brand, prod, buckets[0])
        for f, b in zip(feats, buckets[1:]):
            doc.add(" ")
            write_feature(doc, f, b)
        doc.add(" " + "; ".join(f"{k}: {v}" for k, v in spec_items) + ". " + use_line)

    if "boilerplate" in stuff:
        doc.add(" <p>" if html_style != "plain" else " ")
        boilerplate(doc, cat, brand)
        doc.add("</p>" if html_style != "plain" else "")
    for kind in ("end_list", "tags", "category_claim", "repeat"):
        if kind in stuff:
            n_kw = random.randint(25, 50) if heavy else random.randint(6, 14)
            junk_block(doc, kind, foreign_keywords(cat, quarter, n_kw, sources), html_style)
    if "gift" in stuff:
        g = random.sample(GIFT_SPAM, k=random.randint(3, 7))
        doc.add(" ")
        doc.add(pick([" ", ", "]).join(g), "gift")
    return doc.text, doc.spans


def choose_stuffing(rate: float, heavy_rate: float = 0.0) -> list[str]:
    stuff = []
    if random.random() < 0.12:
        stuff.append("boilerplate")  # same-category seller blurb, independent of spam
    if random.random() < rate:
        n = random.choices([1, 2, 3], weights=[0.40, 0.40, 0.20])[0]
        stuff += random.choices(["end_list", "tags", "inline", "category_claim", "repeat", "gift"],
                                weights=[0.24, 0.18, 0.28, 0.14, 0.08, 0.08], k=n)
        if set(stuff) - {"boilerplate", "gift"} and random.random() < heavy_rate:
            stuff.append("heavy")  # intensity marker: many more keywords
    return sorted(set(stuff))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sc, d = cfg["synthetic"], cfg["data"]
    set_seed(cfg["seed"])
    global COMPETING_RATE
    COMPETING_RATE = sc["competing_rate"]

    cats = list(CATS)
    w = np.array([CATS[c]["weight"] for c in cats])
    start, end = pd.Timestamp(sc["start_date"]), pd.Timestamp(sc["end_date"])
    span_days = (end - start).days

    n_dup = int(sc["near_dup_rate"] * sc["n_rows"])
    rows = []
    for i in range(sc["n_rows"] - n_dup):
        cat = cats[np.random.choice(len(cats), p=w / w.sum())]
        t = start + pd.Timedelta(days=random.randint(0, span_days))
        live = [p for p in CATS[cat]["products"] if pd.Timestamp(p.get("launch", "1900-01-01")) <= t]
        prod = pick(live)
        vague = random.random() < sc["vague_title_rate"]
        shared = random.random() < (0.8 if vague else sc["shared_brand_rate"])
        brand = pick(SHARED_BRANDS) if shared else pick(CATS[cat]["brands"])
        frac = (t - start).days / span_days
        rate = sc["stuff_rate_start"] + frac * (sc["stuff_rate_end"] - sc["stuff_rate_start"])
        stuff = choose_stuffing(rate, sc["heavy_rate"])
        desc, spans = build_desc(cat, prod, brand, stuff, t.quarter)
        rows.append({d["id_col"]: f"SYN{i:05d}", d["title_col"]: make_vague_title(prod, brand) if vague else make_title(cat, prod, brand), d["desc_col"]: desc,
                     d["label_col"]: cat, d["timestamp_col"]: t.date().isoformat(),
                     "gt_junk_spans": json.dumps(spans), "gt_stuff_types": "|".join(s for s in stuff)})

    # Near-duplicate relistings: same description, lightly edited title, later date.
    for j, src in enumerate(random.sample(rows, n_dup)):
        r = dict(src)
        r[d["id_col"]] = f"SYN{len(rows) + j:05d}"
        r[d["title_col"]] = src[d["title_col"]] + pick(["", " - New Version", " (2 Pack)", " NEW"])
        r[d["timestamp_col"]] = (pd.Timestamp(src[d["timestamp_col"]]) + pd.Timedelta(days=random.randint(1, 60))).date().isoformat()
        rows.append(r)

    df = pd.DataFrame(rows).sample(frac=1, random_state=cfg["seed"]).reset_index(drop=True)
    out = resolve(d["path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows -> {out}")
    print(df[d["label_col"]].value_counts().to_string())
    print("stuffed share:", (df["gt_stuff_types"].fillna("").str.replace("boilerplate", "").str.strip("|") != "").mean().round(3))


if __name__ == "__main__":
    main()
