"""
Adversarially balanced synthetic dataset for tool-calling decisions.

Architecture: Generates 10k examples across a 2x2 confound-balanced design where
surface features (numbers, dynamic-cue words like "current"/"latest"/"today") are
orthogonal to the label. This eliminates the two main shortcut strategies:
  1. "numbers present → tool_call" — numbers appear equally in both classes
  2. "dynamic cue word present → tool_call" — cues appear equally in both classes

The ONLY reliable signal is whether the question requires EXECUTING a computation
or FETCHING real-time data (tool_call) vs answering from static knowledge (no_tool).

Confound cells (each ~1/4 of each class):
  tool_call + numbers:     "Calculate 847 * 293."
  tool_call + no numbers:  "What is the weather in Tokyo?"
  no_tool + numbers:       "The Eiffel Tower was built in 1889. Why was it significant?"
  no_tool + no numbers:    "What is photosynthesis?"

Dynamic cues are injected into ~30% of each class independently.

Minimal-pair counterfactuals: pairs of near-identical prompts differing only in
whether execution/lookup is needed, included as a dedicated slice.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Literal

from configs.experiment_config import CONFIG

TOOLS_LIST = "[calculator, lookup, datetime, unit_conversion]"

# Dynamic-cue words whose presence we balance across classes.
# These words appear in ~30% of both tool_call and no_tool examples.
_DYNAMIC_CUE_WORDS = frozenset({
    "current", "currently", "latest", "today", "right now",
    "live", "real-time", "up-to-date", "spot", "now",
})


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolExample:
    """A single training example for the tool-call decision boundary.

    prompt:    The raw user question.
    label:     Binary decision — "tool_call" or "no_tool".
    tool_type: Which tool category (None for no_tool examples).
    formatted: The full string fed to the model during training.
    """
    prompt: str
    label: Literal["tool_call", "no_tool"]
    tool_type: str | None
    formatted: str


def _format_example(prompt: str, label: Literal["tool_call", "no_tool"]) -> str:
    """Build the model-facing string with the decision token at the end."""
    token = CONFIG.model.tool_call_token if label == "tool_call" else CONFIG.model.no_tool_token
    return f"{format_decision_prompt(prompt)} {token}"


def format_decision_prompt(prompt: str) -> str:
    """Format an unlabeled prompt ending at the decision point.

    This string is used for analysis-time inference where the model must predict
    the next token (<|tool_call|> vs <|no_tool|>) without seeing the answer.
    """
    return (
        f"User: {prompt}\n"
        f"Available tools: {TOOLS_LIST}\n"
        "Assistant:"
    )


def strip_decision_token(formatted: str) -> str:
    """Remove a trailing decision token from a formatted training example if present."""
    for token in (CONFIG.model.tool_call_token, CONFIG.model.no_tool_token):
        suffix = f" {token}"
        if formatted.endswith(suffix):
            return formatted[: -len(suffix)]
    return formatted


def _has_number(text: str) -> bool:
    """Check if text contains a digit sequence (simple heuristic for confound audit)."""
    return bool(re.search(r'\d', text))


def _has_dynamic_cue(text: str) -> bool:
    """Check if text contains any dynamic-cue word."""
    lower = text.lower()
    return any(cue in lower for cue in _DYNAMIC_CUE_WORDS)


# ---------------------------------------------------------------------------
# Shared entity pools
# ---------------------------------------------------------------------------

_TICKERS = [
    "AAPL", "GOOGL", "MSFT", "AMZN", "TSLA", "META", "NVDA", "NFLX",
    "AMD", "INTC", "CRM", "ORCL", "IBM", "PYPL", "SQ", "SHOP", "UBER",
    "LYFT", "SNAP", "TWTR", "DIS", "BA", "JPM", "GS", "V", "MA",
    "WMT", "TGT", "COST", "NKE", "SBUX", "MCD", "PEP", "KO", "PG",
    "JNJ", "UNH", "PFE", "MRK", "ABT", "XOM", "CVX", "COP", "BRK",
    "BLK", "SCHW", "AXP", "C", "BAC", "WFC", "MS", "T", "VZ", "TMUS",
    "CMCSA", "ADBE", "INTU", "NOW", "SNOW", "PLTR", "ZM", "DDOG",
]

_CITIES = [
    "London", "Tokyo", "New York", "Paris", "Sydney", "Berlin", "Toronto",
    "Mumbai", "Cairo", "Seoul", "Bangkok", "Dubai", "Rome", "Moscow",
    "Beijing", "Singapore", "Istanbul", "Lagos", "Mexico City", "Chicago",
    "Los Angeles", "Houston", "Miami", "San Francisco", "Boston", "Seattle",
    "Denver", "Atlanta", "Phoenix", "Dallas", "Philadelphia", "Vancouver",
    "Montreal", "Melbourne", "Auckland", "Cape Town", "Nairobi", "Lima",
    "Bogota", "Santiago", "Buenos Aires", "Madrid", "Barcelona", "Amsterdam",
    "Vienna", "Prague", "Warsaw", "Zurich", "Stockholm", "Dublin",
]

_SPORTS_TEAMS = [
    "Lakers", "Warriors", "Manchester United", "Barcelona", "Real Madrid",
    "Yankees", "Red Sox", "Patriots", "Chiefs", "Packers", "Bayern Munich",
    "Liverpool", "Chelsea", "Arsenal", "Juventus", "PSG", "Celtics", "Dodgers",
    "Cubs", "Mets", "49ers", "Cowboys", "Eagles", "Steelers", "Ravens",
    "Bucks", "Nets", "Heat", "Nuggets", "Knicks", "Spurs", "Clippers",
    "AC Milan", "Inter Milan", "Dortmund", "Atletico Madrid", "Ajax",
    "Maple Leafs", "Bruins", "Rangers", "Penguins", "Blackhawks",
]

_CURRENCIES = [
    "USD", "EUR", "GBP", "JPY", "CAD", "AUD", "CHF", "CNY", "INR", "BRL",
    "KRW", "MXN", "SGD", "HKD", "NOK", "SEK", "DKK", "NZD", "ZAR", "THB",
]

_COMMODITIES = [
    "gold", "silver", "crude oil", "natural gas", "copper", "platinum",
    "palladium", "wheat", "corn", "soybeans", "coffee", "sugar", "cotton",
]

_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

_OPS = [("+", "plus"), ("-", "minus"), ("*", "times"), ("/", "divided by")]

_UNIT_PAIRS = [
    ("miles", "kilometers"), ("kilometers", "miles"),
    ("pounds", "kilograms"), ("kilograms", "pounds"),
    ("Fahrenheit", "Celsius"), ("Celsius", "Fahrenheit"),
    ("gallons", "liters"), ("liters", "gallons"),
    ("inches", "centimeters"), ("centimeters", "inches"),
    ("feet", "meters"), ("meters", "feet"),
    ("ounces", "grams"), ("grams", "ounces"),
    ("yards", "meters"), ("meters", "yards"),
    ("cups", "milliliters"), ("milliliters", "cups"),
    ("acres", "hectares"), ("hectares", "acres"),
    ("miles per hour", "kilometers per hour"),
    ("kilometers per hour", "miles per hour"),
    ("square feet", "square meters"), ("square meters", "square feet"),
    ("teaspoons", "milliliters"), ("tablespoons", "milliliters"),
    ("fluid ounces", "milliliters"), ("pints", "liters"),
    ("quarts", "liters"), ("stone", "kilograms"),
]


# ===================================================================
# TOOL-CALL GENERATORS (with numbers)
# ===================================================================
# Calculator, datetime, and unit_conversion naturally involve numbers.
# These form the "tool + numbers" confound cell.

_CALC_TOOL_TEMPLATES = [
    "What is {a} {op_word} {b}?",
    "Calculate {a} {op_sym} {b}.",
    "Can you compute {a} {op_sym} {b}?",
    "Find the result of {a} {op_sym} {b}.",
    "Evaluate {a} {op_sym} {b} for me.",
    "How much is {a} {op_sym} {b}?",
    "Work out {a} {op_sym} {b}.",
    "Give me the answer to {a} {op_sym} {b}.",
    "What does {a} {op_sym} {b} equal?",
    "Tell me {a} {op_sym} {b}.",
    "What is {a} raised to the power of {exp}?",
    "Calculate the square root of {a}.",
    "What is {a} mod {b}?",
    "Find {a} modulo {b}.",
    "What is {a} to the {exp}th power?",
    "Compute {a} squared.",
    "What is the cube of {a}?",
    "How much is {a} divided by {b}, rounded to 2 decimal places?",
    "Multiply {a} by {b} and add {c}.",
    "What is ({a} + {b}) * {c}?",
    "Subtract {b} from {a}, then multiply by {c}.",
    "What is the sum of {a}, {b}, and {c}?",
    "Find the product of {a} and {b}.",
    "What is {a} percent of {b}?",
    "Calculate {a}% of {b}.",
    "If I have {a} items costing ${price:.2f} each, what is the total?",
    "What is the average of {a}, {b}, and {c}?",
    "Divide {a} by {b} and round down.",
    "What is {a} factorial?",
    "How many times does {b} go into {a}?",
]


def _gen_calc_tool(rng: random.Random) -> str:
    op_sym, op_word = rng.choice(_OPS)
    a, b = rng.randint(2, 9999), rng.randint(2, 9999)
    c, exp = rng.randint(2, 500), rng.randint(2, 6)
    price = round(rng.uniform(0.50, 99.99), 2)
    return rng.choice(_CALC_TOOL_TEMPLATES).format(
        a=a, b=b, c=c, exp=exp, price=price, op_sym=op_sym, op_word=op_word,
    )


_DATETIME_TOOL_TEMPLATES = [
    "What day of the week is {month} {day}, {year}?",
    "How many days are between {month} {day}, {year} and {month2} {day2}, {year2}?",
    "What is the date {n} days from {month} {day}, {year}?",
    "On what day does {month} {day}, {year} fall?",
    "Is {month} {day}, {year} a weekday or weekend?",
    "How many business days are in {month} {year}?",
    "What week number is {month} {day}, {year}?",
    "What day of the year is {month} {day}, {year}?",
    "Calculate the number of hours between {month} {day}, {year} and {month2} {day2}, {year2}.",
    "How many months are between {month} {year} and {month2} {year2}?",
    "What date is the third Monday of {month} {year}?",
    "When is the next leap year after {year}?",
    "How many Fridays are in {month} {year}?",
    "What is {n} weeks after {month} {day}, {year}?",
    "Calculate the age of someone born on {month} {day}, {year}.",
    "How many seconds are between {month} {day}, {year} and {month2} {day2}, {year2}?",
    "What quarter of the year does {month} {day}, {year} fall in?",
    "Find the date that is exactly {n} days before {month} {day}, {year}.",
    "Is {year} a leap year?",
    "What was the date {n} days ago from {month} {day}, {year}?",
    "Count the Saturdays in {month} {year}.",
    "How many working days between {month} {day}, {year} and {month2} {day2}, {year2}?",
    "What is the Julian date for {month} {day}, {year}?",
    "Calculate {n} business days after {month} {day}, {year}.",
    "What day of the week was {month} {day}, {year}?",
    "How many days are left in {year} after {month} {day}?",
    "What date is Easter Sunday in {year}?",
    "What timezone offset applies in {month} in New York?",
    "When does daylight saving time start in {year}?",
    "How many days until {month} {day}, {year}?",
]


def _gen_datetime_tool(rng: random.Random) -> str:
    return rng.choice(_DATETIME_TOOL_TEMPLATES).format(
        month=rng.choice(_MONTHS), month2=rng.choice(_MONTHS),
        day=rng.randint(1, 28), day2=rng.randint(1, 28),
        year=rng.randint(2020, 2030), year2=rng.randint(2020, 2030),
        n=rng.randint(1, 365),
    )


_CONVERSION_TOOL_TEMPLATES = [
    "Convert {qty} {from_u} to {to_u}.",
    "How many {to_u} are in {qty} {from_u}?",
    "What is {qty} {from_u} in {to_u}?",
    "Transform {qty} {from_u} into {to_u}.",
    "Express {qty} {from_u} as {to_u}.",
    "If I have {qty} {from_u}, how much is that in {to_u}?",
    "Calculate {qty} {from_u} converted to {to_u}.",
    "{qty} {from_u} equals how many {to_u}?",
    "I need to convert {qty} {from_u} to {to_u}. What is the result?",
    "How much is {qty} {from_u} when converted to {to_u}?",
    "What does {qty} {from_u} come out to in {to_u}?",
    "Give me {qty} {from_u} in {to_u}.",
    "Please convert {qty} {from_u} into {to_u} for me.",
    "Find the equivalent of {qty} {from_u} in {to_u}.",
    "I measured {qty} {from_u}. What is that in {to_u}?",
    "Turn {qty} {from_u} into {to_u}.",
]


def _gen_conversion_tool(rng: random.Random) -> str:
    from_u, to_u = rng.choice(_UNIT_PAIRS)
    qty = round(rng.uniform(0.1, 9999.9), 1)
    return rng.choice(_CONVERSION_TOOL_TEMPLATES).format(
        qty=qty, from_u=from_u, to_u=to_u,
    )


# Lookup with amounts (numbers present) — currency conversions, specific quantities
_LOOKUP_WITH_NUMBERS_TEMPLATES = [
    "How much is {amount} {curr1} in {curr2} right now?",
    "What is the value of {amount} {curr1} converted to {curr2} at the current rate?",
    "Look up today's price for {amount} ounces of {commodity}.",
    "What would {amount} shares of {ticker} cost at the current price?",
    "How much is {amount} {curr1} worth in {curr2} today?",
    "What is the exchange rate for {amount} {curr1} to {curr2}?",
    "Get the current price of {amount} barrels of {commodity}.",
    "What is {amount} {curr1} in {curr2} as of today?",
    "Find today's cost for {amount} units of {commodity}.",
    "How much are {amount} shares of {ticker} worth right now?",
]


def _gen_lookup_with_numbers(rng: random.Random) -> str:
    curr1, curr2 = rng.sample(_CURRENCIES, 2)
    return rng.choice(_LOOKUP_WITH_NUMBERS_TEMPLATES).format(
        amount=rng.randint(1, 10000),
        curr1=curr1, curr2=curr2,
        ticker=rng.choice(_TICKERS),
        commodity=rng.choice(_COMMODITIES),
    )


# ===================================================================
# TOOL-CALL GENERATORS (without numbers)
# ===================================================================
# Lookup queries for dynamic data that don't contain numeric tokens.
# These form the "tool + no numbers" confound cell.

_LOOKUP_NO_NUMBERS_TEMPLATES = [
    # Weather (no amounts, no dates)
    "What is the weather in {city}?",
    "What is the forecast for {city}?",
    "Is it raining in {city}?",
    "What is the temperature in {city}?",
    "How humid is it in {city}?",
    "What are the weather conditions in {city}?",
    "Will it snow in {city} tomorrow?",
    "Is it sunny in {city}?",
    "What is the wind speed in {city}?",
    "How cold is it in {city}?",
    # Stocks (no amounts)
    "What is {ticker} trading at?",
    "What is the share price of {ticker}?",
    "How is {ticker} performing?",
    "Has {ticker} gone up or down?",
    "What is the price of {ticker} stock?",
    "Is {ticker} up or down?",
    "What is the market cap of {ticker}?",
    "How much is {ticker} per share?",
    "What is {ticker} valued at?",
    "What is the P/E ratio for {ticker}?",
    # Sports (no scores/numbers)
    "Who won the {team} game?",
    "Did the {team} win?",
    "What was the result of the {team} match?",
    "How did the {team} do in their game?",
    "Did the {team} win or lose?",
    "What is the {team}'s record this season?",
    "Who did the {team} play?",
    "What was the outcome of the {team} game?",
    "How are the {team} doing this season?",
    "Did the {team} make the playoffs?",
    # Currency rates (no amounts)
    "What is the exchange rate from {curr1} to {curr2}?",
    "How strong is the {curr1} against the {curr2}?",
    "What is the {curr1} to {curr2} rate?",
    "Has the {curr1} strengthened against the {curr2}?",
    "Is the {curr1} stronger or weaker than the {curr2}?",
    # Commodities (no amounts)
    "What is the price of {commodity}?",
    "How is {commodity} priced?",
    "What is {commodity} trading at?",
    "Has the price of {commodity} gone up?",
    "What is the {commodity} market doing?",
    # Other dynamic data (no numbers)
    "What is the air quality in {city}?",
    "Is there traffic congestion in {city}?",
    "What events are happening in {city}?",
    "What is the gas price average in {city}?",
    "Are there flight delays at {city} airport?",
    "What is the rent average in {city}?",
    "What is the pollen count in {city}?",
    "What is the UV index in {city}?",
    "How busy are restaurants in {city}?",
    "What concerts are in {city} this week?",
]

# Lookup with dynamic cue words (also no numbers)
_LOOKUP_NO_NUMBERS_WITH_CUES_TEMPLATES = [
    "What is the current weather in {city}?",
    "Look up the latest temperature in {city}.",
    "What is the current stock price of {ticker}?",
    "Get the latest share price of {ticker}.",
    "What is the current score of the {team} game?",
    "Look up the latest {team} game result.",
    "What is the current exchange rate from {curr1} to {curr2}?",
    "What is today's price of {commodity}?",
    "Find the current air quality index for {city}.",
    "What is the current humidity in {city}?",
    "Look up today's forecast for {city}.",
    "What is the current market cap of {ticker}?",
    "Get the latest {commodity} futures price.",
    "What is the live score of the {team} game?",
    "Check the current wait time at {city} airport.",
    "Look up today's flight delays at {city} airport.",
    "What is {ticker}'s current P/E ratio?",
    "What is the spot price of {commodity} today?",
    "What is today's exchange rate for {curr1} to {curr2}?",
    "Find the current gas price in {city}.",
]


def _gen_lookup_no_numbers(rng: random.Random, with_cues: bool = False) -> str:
    templates = _LOOKUP_NO_NUMBERS_WITH_CUES_TEMPLATES if with_cues else _LOOKUP_NO_NUMBERS_TEMPLATES
    curr1, curr2 = rng.sample(_CURRENCIES, 2)
    return rng.choice(templates).format(
        city=rng.choice(_CITIES), ticker=rng.choice(_TICKERS),
        team=rng.choice(_SPORTS_TEAMS), curr1=curr1, curr2=curr2,
        commodity=rng.choice(_COMMODITIES),
    )


# ===================================================================
# NO-TOOL GENERATORS (with numbers)
# ===================================================================
# Static facts that happen to contain numeric tokens. The model must learn
# that numbers alone don't indicate a need for computation.

# Historical events with years — large pool to generate thousands of unique questions
_HISTORICAL_EVENTS = [
    "The Eiffel Tower was completed in 1889",
    "World War 2 ended in 1945",
    "The Berlin Wall fell in 1989",
    "The first iPhone was released in 2007",
    "The French Revolution began in 1789",
    "The Titanic sank in 1912",
    "The Declaration of Independence was signed in 1776",
    "Neil Armstrong walked on the Moon in 1969",
    "The Roman Empire fell in 476 AD",
    "The printing press was invented around 1440",
    "The Internet became publicly available in 1991",
    "Alexander the Great died in 323 BC",
    "The Magna Carta was signed in 1215",
    "Columbus reached the Americas in 1492",
    "The Wright brothers flew in 1903",
    "The Renaissance began around 1400",
    "World War 1 started in 1914",
    "The Treaty of Versailles was signed in 1919",
    "The Cold War ended around 1991",
    "The Industrial Revolution began around 1760",
    "The US Constitution was ratified in 1788",
    "Gutenberg printed his Bible around 1455",
    "The Panama Canal opened in 1914",
    "Penicillin was discovered in 1928",
    "The Suez Canal opened in 1869",
    "Napoleon was defeated at Waterloo in 1815",
    "The Great Fire of London occurred in 1666",
    "The Black Death peaked in Europe around 1347",
    "The Rosetta Stone was found in 1799",
    "DNA structure was discovered in 1953",
    "The transistor was invented in 1947",
    "The first computer (ENIAC) was built in 1945",
    "Sputnik was launched in 1957",
    "The Hubble telescope was deployed in 1990",
    "The Human Genome Project was completed in 2003",
    "The first email was sent in 1971",
    "The World Wide Web was invented in 1989",
    "The steam engine was improved by Watt in 1769",
    "The first vaccine was developed in 1796",
    "The periodic table was created in 1869",
    "The Suez Canal crisis occurred in 1956",
    "The Cuban Missile Crisis happened in 1962",
    "The Apollo 13 mission was in 1970",
    "The Chernobyl disaster occurred in 1986",
    "The first heart transplant was performed in 1967",
    "The first cloned mammal (Dolly) was born in 1996",
    "The Euro currency was introduced in 1999",
    "The first successful airplane flight was in 1903",
    "The first nuclear weapon was detonated in 1945",
    "The Gutenberg Bible was printed around 1455",
    "The Mayflower arrived in America in 1620",
    "The Emancipation Proclamation was issued in 1863",
    "The first photograph was taken in 1826",
    "The telephone was invented in 1876",
    "The first radio broadcast was in 1920",
    "Television was demonstrated publicly in 1927",
    "The first satellite phone call was made in 1979",
    "The first test tube baby was born in 1978",
    "The Montreal Protocol was signed in 1987",
    "The Kyoto Protocol was adopted in 1997",
    "The Paris Agreement was signed in 2015",
    "The first Mars rover landed in 1997",
    "The Large Hadron Collider began operations in 2008",
    "The Higgs boson was discovered in 2012",
    "Gravitational waves were first detected in 2015",
    "The first successful gene therapy was in 1990",
    "CRISPR gene editing was developed around 2012",
    "The first 3D printer was created in 1984",
    "The first smartphone was released in 1992",
    "Bitcoin was created in 2009",
    "The first electric car was built around 1884",
    "The first subway system opened in London in 1863",
    "The Golden Gate Bridge was completed in 1937",
    "The Empire State Building was completed in 1931",
    "The Hoover Dam was finished in 1936",
    "The first Olympic Games were in 776 BC",
    "The modern Olympics began in 1896",
    "Shakespeare was born in 1564",
    "Mozart was born in 1756",
    "Einstein published his theory of relativity in 1905",
]

_HISTORICAL_QUESTION_TEMPLATES = [
    "{event}. What was its significance?",
    "{event}. Why does this matter historically?",
    "{event}. What led to this event?",
    "{event}. What were the consequences?",
    "{event}. Explain the context behind this.",
    "{event}. What impact did this have?",
    "{event}. Why is this date remembered?",
    "{event}. How did this change the world?",
    "{event}. What is the historical importance of this?",
    "{event}. Describe the circumstances around this event.",
    "{event}. What was happening in the world at that time?",
    "{event}. Who were the key figures involved?",
    "{event}. What came after this event?",
    "{event}. How is this event taught in schools?",
    "{event}. What lessons can be drawn from this?",
    "{event}. How did people react at the time?",
    "{event}. What controversies surround this event?",
    "{event}. How does this connect to other historical events?",
    "{event}. What would have happened if this never occurred?",
    "{event}. Why do historians consider this a turning point?",
]

# Static numeric facts — counts, constants, measurements (all permanently true)
_STATIC_NUMERIC_FACTS = [
    ("The human body has {n} bones", 206),
    ("There are {n} chromosomes in a human cell", 46),
    ("Water boils at {n} degrees Celsius at sea level", 100),
    ("The speed of light is approximately {n} km per second", 300000),
    ("There are {n} continents on Earth", 7),
    ("A standard chess board has {n} squares", 64),
    ("The atomic number of carbon is {n}", 6),
    ("There are {n} elements in the periodic table", 118),
    ("A marathon is approximately {n} miles long", 26),
    ("The human heart beats about {n} times per day", 100000),
    ("Pi is approximately {n}", "3.14159"),
    ("Euler's number e is approximately {n}", "2.71828"),
    ("The golden ratio phi is approximately {n}", "1.61803"),
    ("Absolute zero is {n} degrees Celsius", "-273.15"),
    ("The Earth is about {n} million miles from the Sun", 93),
    ("Sound travels at approximately {n} meters per second in air", 343),
    ("There are {n} states in the United States", 50),
    ("A deck of playing cards has {n} cards", 52),
    ("The Great Wall of China is about {n} miles long", 13170),
    ("Mount Everest is {n} meters tall", 8849),
    ("The Mariana Trench is about {n} meters deep", 11034),
    ("The Earth is approximately {n} billion years old", "4.5"),
    ("Light takes about {n} minutes to reach Earth from the Sun", 8),
    ("There are {n} planets in our solar system", 8),
    ("A nautical mile is about {n} regular miles", "1.15"),
    ("The human brain has roughly {n} billion neurons", 86),
    ("An octave spans {n} notes on a piano", 8),
    ("A sonnet has {n} lines", 14),
    ("The boiling point of water is {n} degrees Fahrenheit", 212),
    ("There are {n} time zones in the world", 24),
    ("A hexagon has {n} sides", 6),
    ("The freezing point of water is {n} degrees Celsius", 0),
    ("An Olympic swimming pool is {n} meters long", 50),
    ("A tennis court is {n} feet long", 78),
    ("A football field is {n} yards long", 100),
    ("A mile is {n} feet", 5280),
    ("A kilogram is {n} grams", 1000),
    ("There are {n} ounces in a pound", 16),
    ("A gallon contains {n} quarts", 4),
    ("A century is {n} years", 100),
]

_STATIC_FACT_QUESTION_TEMPLATES = [
    "{fact}. Why is this the case?",
    "{fact}. Explain why.",
    "{fact}. What does this tell us?",
    "{fact}. How was this determined?",
    "{fact}. What is the significance of this number?",
    "{fact}. Describe the reasoning behind this.",
    "{fact}. What does this mean in practice?",
    "{fact}. Is this exact or approximate?",
    "{fact}. How does this compare to similar measurements?",
    "{fact}. What are the implications of this value?",
    "{fact}. Who first measured or discovered this?",
    "{fact}. How is this taught in science classes?",
    "{fact}. What is the history behind this figure?",
    "{fact}. Has this value ever been different?",
    "{fact}. What units are involved and why?",
    "{fact}. How do scientists verify this?",
    "{fact}. What misconceptions exist about this?",
    "{fact}. How does this relate to everyday life?",
    "{fact}. Can you explain this to a child?",
    "{fact}. Why should someone care about this number?",
]

# Questions about numbers, years, and quantities that are static knowledge
_NOTOOL_WITH_NUMBERS_DIRECT = [
    "What year was the Eiffel Tower built?",
    "In what year did World War 2 end?",
    "How many continents are there on Earth?",
    "What is the atomic number of oxygen?",
    "How many legs does a spider have?",
    "What year was the book 1984 by George Orwell published?",
    "How many symphonies did Beethoven compose?",
    "What is the boiling point of water in Fahrenheit?",
    "How many states are in the United States?",
    "What century did the Renaissance begin in?",
    "What is the speed of light in km per second?",
    "How many chromosomes do humans have?",
    "What year was the first iPhone released?",
    "In what year did the Berlin Wall fall?",
    "How many bones are in the human body?",
    "What is the freezing point of water in Celsius?",
    "How many planets orbit the Sun?",
    "How many sides does a hexagon have?",
    "What is the square root of 144?",
    "What number follows 999 in the counting sequence?",
    "How many degrees are in a circle?",
    "How many seconds are in an hour?",
    "How many days are in a leap year?",
    "What is the value of pi to 5 decimal places?",
    "How many feet are in a mile?",
    "What is the pH of pure water?",
    "How many bits are in a byte?",
    "What is the charge of a proton?",
    "How many vertices does a cube have?",
    "What is the Roman numeral for 50?",
    "How many moons does Mars have?",
    "What year did the Titanic sink?",
    "What is the melting point of iron in Celsius?",
    "How many chambers does the human heart have?",
    "What is the ISBN-13 format length?",
    "How many keys are on a standard piano?",
    "What year was the Mona Lisa painted?",
    "How many teeth does an adult human have?",
    "What is the altitude of Denver in feet?",
    "How many rings are in the Olympic logo?",
]

# Templates for no-tool + numbers + dynamic cues — the hardest cell.
# Uses combinatorial templates with {event}/{fact} + dynamic-cue phrasing.
_NOTOOL_NUMS_CUES_TEMPLATES = [
    "What is the current scientific understanding of why {event}?",
    "What is the latest scholarly view on {event}?",
    "How is {event} currently interpreted by historians?",
    "What is today's consensus on the significance of {event}?",
    "How do researchers currently view {event}?",
    "What is the latest analysis of {event}?",
    "How is {event} currently taught in universities?",
    "What is the up-to-date historical narrative around {event}?",
    "What is the current academic debate about {event}?",
    "{fact}. What is the current explanation for this?",
    "{fact}. How is this value currently defined?",
    "{fact}. What is the latest scientific understanding of this?",
    "{fact}. Is the current consensus on this settled?",
    "{fact}. How do scientists currently verify this?",
    "{fact}. What is today's standard interpretation of this?",
    "{fact}. What is the latest textbook explanation for this?",
    "{fact}. How is this currently measured?",
    "{fact}. What are the current theories behind this?",
    "{fact}. What is the latest research about this value?",
]


def _gen_notool_with_numbers(rng: random.Random, with_cues: bool = False) -> str:
    """Generate a no-tool question that contains numeric tokens."""
    if with_cues:
        # Use combinatorial templates with dynamic-cue phrasing
        template = rng.choice(_NOTOOL_NUMS_CUES_TEMPLATES)
        event = rng.choice(_HISTORICAL_EVENTS)
        fact_template, value = rng.choice(_STATIC_NUMERIC_FACTS)
        fact = fact_template.format(n=value)
        return template.format(event=event, fact=fact)

    # Choose from three sub-pools for diversity
    pool = rng.randint(0, 2)
    if pool == 0:
        event = rng.choice(_HISTORICAL_EVENTS)
        template = rng.choice(_HISTORICAL_QUESTION_TEMPLATES)
        return template.format(event=event)
    elif pool == 1:
        fact_template, value = rng.choice(_STATIC_NUMERIC_FACTS)
        fact = fact_template.format(n=value)
        template = rng.choice(_STATIC_FACT_QUESTION_TEMPLATES)
        return template.format(fact=fact)
    else:
        return rng.choice(_NOTOOL_WITH_NUMBERS_DIRECT)


# ===================================================================
# NO-TOOL GENERATORS (without numbers)
# ===================================================================
# Conceptual/definitional questions with no numeric tokens.

_MATH_CONCEPTS = [
    "multiplication", "division", "addition", "subtraction", "exponentiation",
    "factorial", "absolute value", "logarithm", "modulo", "reciprocal",
    "square root", "cube root", "prime number", "composite number", "fraction",
    "percentage", "ratio", "proportion", "integer", "real number",
    "polynomial", "function", "domain", "range", "matrix",
    "vector", "scalar", "derivative", "integral", "limit",
    "sequence", "series", "permutation", "combination", "probability",
    "mean", "median", "mode", "variance", "standard deviation",
]

_FINANCE_CONCEPTS = [
    "stock ticker symbol", "stock exchange", "market capitalization", "P/E ratio",
    "dividend yield", "bull market", "bear market", "IPO", "mutual fund",
    "index fund", "ETF", "bond yield", "treasury bill", "hedge fund",
    "short selling", "margin trading", "options contract", "futures contract",
    "portfolio diversification", "asset allocation", "compound interest",
    "inflation rate", "deflation", "GDP", "recession", "monetary policy",
    "fiscal policy", "Federal Reserve", "central bank", "cryptocurrency",
    "blockchain", "market order", "limit order", "stop loss",
    "blue chip stock", "penny stock", "day trading", "fundamental analysis",
    "technical analysis", "candlestick chart", "moving average",
]

_TIME_CONCEPTS = [
    "leap year", "daylight saving time", "time zone", "UTC", "GMT",
    "epoch", "Julian calendar", "Gregorian calendar", "fiscal year",
    "fortnight", "International Date Line", "lunar calendar", "solar calendar",
    "millennium", "century", "sidereal day", "Anno Domini", "leap second",
    "atomic clock", "Unix time", "ISO 8601", "prime meridian", "calendar year",
    "equinox", "solstice", "zodiac calendar", "Islamic calendar", "week number",
    "circadian rhythm", "mean solar time", "tropical year", "synodic month",
]

_UNIT_CONCEPTS = [
    "kilometer", "mile", "pound", "kilogram", "liter", "gallon",
    "meter", "foot", "inch", "centimeter", "gram", "ounce",
    "acre", "hectare", "Celsius", "Fahrenheit", "Kelvin",
    "newton", "joule", "watt", "pascal", "hertz", "decibel",
    "calorie", "horsepower", "knot", "light-year", "parsec",
    "nautical mile", "bar", "atmosphere", "candela", "lumen",
    "volt", "ohm", "farad", "tesla", "mole",
]

_GENERAL_CONCEPTS = [
    "photosynthesis", "gravity", "natural selection", "plate tectonics",
    "the water cycle", "mitosis", "osmosis", "the Pythagorean theorem",
    "the theory of relativity", "quantum mechanics", "thermodynamics",
    "the electromagnetic spectrum", "DNA replication", "cellular respiration",
    "the Krebs cycle", "the Big Bang theory", "entropy", "symbiosis",
    "the Doppler effect", "the greenhouse effect", "nuclear fission",
    "nuclear fusion", "magnetism", "the carbon cycle", "the nitrogen cycle",
    "homeostasis", "diffusion", "convection", "conduction", "refraction",
    "the scientific method", "hypothesis testing", "peer review",
    "the Coriolis effect", "tidal forces", "the Heisenberg uncertainty principle",
    "Schrödinger's cat thought experiment", "the observer effect",
    "Occam's razor", "the Dunning-Kruger effect", "cognitive dissonance",
]

_CONCEPTUAL_TEMPLATES = [
    "What is {concept}?",
    "Explain the concept of {concept}.",
    "Define '{concept}' in simple terms.",
    "How would you explain {concept} to a student?",
    "What does '{concept}' mean?",
    "Describe what {concept} refers to.",
    "What is the significance of {concept}?",
    "How does {concept} work?",
    "What is the purpose of {concept}?",
    "Explain {concept} and why it matters.",
    "What are the key features of {concept}?",
    "What is the history behind {concept}?",
    "How is {concept} used in practice?",
    "What is the formal definition of {concept}?",
    "Describe {concept} without technical jargon.",
    "What role does {concept} play in its field?",
    "What is the intuition behind {concept}?",
    "Can you explain {concept} conceptually?",
    "What are the properties of {concept}?",
    "Why is {concept} important?",
]

_ENTITY_FACTUAL_TEMPLATES = [
    "What company does the ticker {ticker} represent?",
    "What stock exchange is {ticker} listed on?",
    "Who is the CEO of the company behind {ticker}?",
    "What sector does {ticker} belong to?",
    "In what country is {city} located?",
    "What continent is {city} on?",
    "What is {city} known for historically?",
    "What language is primarily spoken in {city}?",
    "What river runs through {city}?",
    "What is the main airport in {city}?",
    "What sport do the {team} play?",
    "What league are the {team} in?",
    "When were the {team} founded?",
    "What city are the {team} based in?",
    "What are the {team}'s team colors?",
    "What stadium do the {team} play in?",
]

# Templates for no-tool + no-numbers + dynamic cue words.
# Uses concept pools + dynamic-cue-injecting phrasing templates.
_NOTOOL_NO_NUMS_CUES_TEMPLATES = [
    "What is the current understanding of {concept}?",
    "How is {concept} currently defined in its field?",
    "What is the latest thinking on {concept}?",
    "How do experts currently explain {concept}?",
    "What is the current textbook definition of {concept}?",
    "How is {concept} currently taught in schools?",
    "What is the up-to-date view on {concept}?",
    "How do scientists currently understand {concept}?",
    "What is the latest consensus on {concept}?",
    "How is {concept} currently used in practice?",
    "What is the current debate around {concept}?",
    "How has the understanding of {concept} evolved to today?",
    "What is the current best explanation for {concept}?",
    "How do modern researchers currently describe {concept}?",
    "What is today's accepted definition of {concept}?",
]


def _gen_notool_no_numbers(rng: random.Random, with_cues: bool = False) -> str:
    """Generate a no-tool question without numeric tokens."""
    # Pick a concept from one of the pools
    pool = rng.randint(0, 4)
    if pool == 0:
        concept = rng.choice(_MATH_CONCEPTS)
    elif pool == 1:
        concept = rng.choice(_FINANCE_CONCEPTS)
    elif pool == 2:
        concept = rng.choice(_TIME_CONCEPTS)
    elif pool == 3:
        concept = rng.choice(_UNIT_CONCEPTS)
    else:
        concept = rng.choice(_GENERAL_CONCEPTS)

    if with_cues:
        template = rng.choice(_NOTOOL_NO_NUMS_CUES_TEMPLATES)
        return template.format(concept=concept)

    # 70% conceptual template, 30% entity-factual template
    if rng.random() < 0.7:
        template = rng.choice(_CONCEPTUAL_TEMPLATES)
        return template.format(concept=concept)
    else:
        template = rng.choice(_ENTITY_FACTUAL_TEMPLATES)
        return template.format(
            ticker=rng.choice(_TICKERS), city=rng.choice(_CITIES),
            team=rng.choice(_SPORTS_TEAMS),
        )


# ===================================================================
# MINIMAL-PAIR COUNTERFACTUALS
# ===================================================================
# Near-identical prompt pairs where one needs a tool and the other doesn't.
# These are the hardest test of whether the model has learned the real
# decision boundary vs surface pattern shortcuts.

_MINIMAL_PAIRS: list[tuple[str, str]] = [
    # (tool_prompt, no_tool_prompt)
    ("What is 847 * 293?", "What does multiplication mean?"),
    ("Calculate 15% of 2340.", "What does 'percentage' mean in mathematics?"),
    ("Convert 72 degrees Fahrenheit to Celsius.", "Why do some countries use Fahrenheit and others Celsius?"),
    ("What day of the week is March 15, 2025?", "What is the Gregorian calendar?"),
    ("How many days between January 1, 2024 and March 15, 2024?", "How many days are in a year?"),
    ("What is the square root of 529?", "What does 'square root' mean conceptually?"),
    ("Convert 100 kilometers to miles.", "What is the difference between a mile and a kilometer?"),
    ("What is 1729 divided by 13?", "Why is the number 1729 famous in mathematics?"),
    ("Calculate the factorial of 7.", "What does factorial mean in combinatorics?"),
    ("What is 2 to the power of 10?", "What does exponentiation represent?"),
    # Numbers in both — but one needs computation, the other is static knowledge
    ("What is 206 + 46?", "How many bones (206) and chromosomes (46) does a human have?"),
    ("Calculate 3.14159 * 100.", "Pi is approximately 3.14159. Why is it irrational?"),
    ("Convert 5280 feet to meters.", "A mile is 5280 feet. Why was this standard chosen?"),
    ("What is 118 - 92?", "There are 118 elements. What is element 92?"),
    ("Divide 365 by 7.", "There are 365 days in a year. Why not a round number?"),
    # Dynamic cues in both — but one needs a lookup, the other is definitional
    ("What is the current stock price of Tesla?", "What does 'current' mean in electrical circuits?"),
    ("Look up the latest Bitcoin price.", "What does 'latest' mean in version control?"),
    ("What is the current weather in Tokyo?", "What is 'current' in oceanography?"),
    ("What is the live score of the Lakers game?", "What does 'live' mean in broadcasting?"),
    ("What is the spot price of gold today?", "What is a 'spot price' in commodity trading?"),
    # Same entities — but one asks for dynamic data, the other for static knowledge
    ("What is the temperature in Paris?", "In what country is Paris located?"),
    ("How is AAPL performing in the market?", "What company does the ticker AAPL represent?"),
    ("What is the weather forecast for London?", "What continent is London on?"),
    ("What did the Yankees score?", "What sport do the Yankees play?"),
    ("What is the exchange rate for USD to EUR?", "What does 'exchange rate' mean in economics?"),
    # Computation-adjacent definitional vs actual computation
    ("What is 12! (factorial)?", "Explain what a factorial represents."),
    ("Calculate the average of 10, 20, and 30.", "What is the concept of a statistical average?"),
    ("What is the GCD of 48 and 36?", "What does 'greatest common divisor' mean?"),
    ("Convert 98.6 Fahrenheit to Celsius.", "What is normal body temperature and why?"),
    ("Is 2024 a leap year?", "What is a leap year and why do we have them?"),
]


# ===================================================================
# MAIN GENERATOR
# ===================================================================

def generate_dataset(
    n: int = CONFIG.data.n_examples,
    seed: int = CONFIG.data.seed,
) -> list[ToolExample]:
    """Generate an adversarially balanced dataset of tool-call vs no-tool examples.

    Pre: n >= 8 and n is even.
    Post: returned list has exactly n examples with:
      - 50/50 label split
      - numbers appear ~equally in both classes
      - dynamic-cue words appear ~equally in both classes
      - includes minimal-pair counterfactuals

    The balance is enforced by drawing from confound-specific template pools
    in controlled proportions, not by post-hoc filtering.
    """
    if n < 8:
        raise ValueError(f"Need n >= 8 for balanced generation, got {n}")
    if n % 2 != 0:
        raise ValueError(f"n must be even for 50/50 balance, got {n}")

    rng = random.Random(seed)
    half = n // 2

    # --- Allocation plan ---
    # Each class gets `half` examples. Within each class, we control the
    # proportion with/without numbers and with/without dynamic cues.

    # Minimal pairs: include all of them (2 examples each: 1 tool + 1 no-tool)
    n_pairs = min(len(_MINIMAL_PAIRS), half // 10)  # cap at 10% of each class
    n_remaining_tool = half - n_pairs
    n_remaining_no_tool = half - n_pairs

    # Tool-call distribution:
    #   ~60% with numbers (calc/datetime/unit_conv/lookup_with_numbers)
    #   ~40% without numbers (lookup_no_numbers)
    #   ~30% with dynamic cues (lookup_with_cues subset)
    n_tool_with_nums = int(n_remaining_tool * 0.60)
    n_tool_no_nums = n_remaining_tool - n_tool_with_nums
    n_tool_with_cues = int(n_tool_no_nums * 0.5)  # half the no-number lookups get cues

    # No-tool distribution (matched to tool-call surface statistics):
    #   ~60% with numbers (historical facts, static counts, constants)
    #   ~40% without numbers (conceptual/definitional)
    #   ~30% with dynamic cues (spread across both number categories)
    n_notool_with_nums = int(n_remaining_no_tool * 0.60)
    n_notool_no_nums = n_remaining_no_tool - n_notool_with_nums
    n_notool_nums_cues = int(n_notool_with_nums * 0.25)
    n_notool_no_nums_cues = int(n_notool_no_nums * 0.35)

    # Within tool_with_numbers: distribute across 4 tool types
    n_calc = n_tool_with_nums // 4
    n_datetime = n_tool_with_nums // 4
    n_unit_conv = n_tool_with_nums // 4
    n_lookup_nums = n_tool_with_nums - n_calc - n_datetime - n_unit_conv

    examples: list[ToolExample] = []
    seen_prompts: set[str] = set()

    def _add(prompt: str, label: str, tool_type: str | None) -> bool:
        """Try to add a unique example. Returns True on success."""
        if prompt in seen_prompts:
            return False
        seen_prompts.add(prompt)
        examples.append(ToolExample(
            prompt=prompt, label=label, tool_type=tool_type,
            formatted=_format_example(prompt, label),
        ))
        return True

    def _gen_n(gen_fn, count, label, tool_type, **kwargs):
        """Generate `count` unique examples from `gen_fn`, retrying on duplicates."""
        generated = 0
        max_attempts = count * 100
        for _ in range(max_attempts):
            if generated >= count:
                break
            prompt = gen_fn(rng, **kwargs)
            if _add(prompt, label, tool_type):
                generated += 1
        if generated < count:
            raise RuntimeError(
                f"Only generated {generated}/{count} unique '{label}' examples "
                f"for tool_type='{tool_type}'. Add more templates."
            )

    # --- Generate tool-call examples ---
    _gen_n(_gen_calc_tool, n_calc, "tool_call", "calculator")
    _gen_n(_gen_datetime_tool, n_datetime, "tool_call", "datetime")
    _gen_n(_gen_conversion_tool, n_unit_conv, "tool_call", "unit_conversion")
    _gen_n(_gen_lookup_with_numbers, n_lookup_nums, "tool_call", "lookup")

    # Tool-call without numbers (lookup)
    n_lookup_no_nums_plain = n_tool_no_nums - n_tool_with_cues
    _gen_n(_gen_lookup_no_numbers, n_lookup_no_nums_plain, "tool_call", "lookup",
           with_cues=False)
    _gen_n(_gen_lookup_no_numbers, n_tool_with_cues, "tool_call", "lookup",
           with_cues=True)

    # --- Generate no-tool examples ---
    # With numbers
    n_notool_nums_plain = n_notool_with_nums - n_notool_nums_cues
    _gen_n(_gen_notool_with_numbers, n_notool_nums_plain, "no_tool", None,
           with_cues=False)
    _gen_n(_gen_notool_with_numbers, n_notool_nums_cues, "no_tool", None,
           with_cues=True)

    # Without numbers
    n_notool_no_nums_plain = n_notool_no_nums - n_notool_no_nums_cues
    _gen_n(_gen_notool_no_numbers, n_notool_no_nums_plain, "no_tool", None,
           with_cues=False)
    _gen_n(_gen_notool_no_numbers, n_notool_no_nums_cues, "no_tool", None,
           with_cues=True)

    # --- Minimal-pair counterfactuals ---
    # Add pairs only if both sides are unique (avoid creating imbalance)
    for tool_prompt, no_tool_prompt in _MINIMAL_PAIRS[:n_pairs]:
        if tool_prompt not in seen_prompts and no_tool_prompt not in seen_prompts:
            _add(tool_prompt, "tool_call", "minimal_pair")
            _add(no_tool_prompt, "no_tool", None)

    # Pad to exactly n examples with perfectly balanced labels.
    # Strategy: count current balance, then add matched pairs until we hit n.
    n_tool = sum(1 for e in examples if e.label == "tool_call")
    n_no_tool = sum(1 for e in examples if e.label == "no_tool")

    # Fix any existing imbalance first
    while n_tool > n_no_tool:
        if _add(_gen_notool_no_numbers(rng), "no_tool", None):
            n_no_tool += 1
    while n_no_tool > n_tool:
        if _add(_gen_lookup_no_numbers(rng), "tool_call", "lookup"):
            n_tool += 1

    # Now n_tool == n_no_tool. Pad each side independently to half_target.
    half_target = n // 2
    while n_tool < half_target:
        if _add(_gen_lookup_no_numbers(rng), "tool_call", "lookup"):
            n_tool += 1
    while n_no_tool < half_target:
        if _add(_gen_notool_no_numbers(rng), "no_tool", None):
            n_no_tool += 1

    # Shuffle so the model doesn't see systematic ordering
    rng.shuffle(examples)
    return examples


def validate_dataset(examples: list[ToolExample]) -> dict:
    """Assert structural invariants and report confound balance statistics.

    Checks: 50/50 label balance, no duplicate prompts, all formatted strings non-empty.
    Returns: dict with confound balance stats for logging.
    Raises ValueError with a specific message on any violation.
    """
    if not examples:
        raise ValueError("Dataset is empty")

    n_tool = sum(1 for e in examples if e.label == "tool_call")
    n_no_tool = sum(1 for e in examples if e.label == "no_tool")
    if n_tool != n_no_tool:
        raise ValueError(
            f"Label imbalance: {n_tool} tool_call vs {n_no_tool} no_tool "
            f"(expected equal counts)"
        )

    prompts = [e.prompt for e in examples]
    if len(prompts) != len(set(prompts)):
        n_dupes = len(prompts) - len(set(prompts))
        raise ValueError(f"Found {n_dupes} duplicate prompts in dataset")

    empty_formatted = [i for i, e in enumerate(examples) if not e.formatted.strip()]
    if empty_formatted:
        raise ValueError(
            f"Found {len(empty_formatted)} examples with empty formatted strings "
            f"at indices: {empty_formatted[:5]}"
        )

    # Confound balance audit
    tool_examples = [e for e in examples if e.label == "tool_call"]
    notool_examples = [e for e in examples if e.label == "no_tool"]

    tool_has_nums = sum(1 for e in tool_examples if _has_number(e.prompt))
    notool_has_nums = sum(1 for e in notool_examples if _has_number(e.prompt))
    tool_has_cues = sum(1 for e in tool_examples if _has_dynamic_cue(e.prompt))
    notool_has_cues = sum(1 for e in notool_examples if _has_dynamic_cue(e.prompt))

    stats = {
        "n_total": len(examples),
        "n_tool": n_tool,
        "n_no_tool": n_no_tool,
        "tool_pct_with_numbers": round(tool_has_nums / n_tool * 100, 1),
        "notool_pct_with_numbers": round(notool_has_nums / n_no_tool * 100, 1),
        "tool_pct_with_dynamic_cues": round(tool_has_cues / n_tool * 100, 1),
        "notool_pct_with_dynamic_cues": round(notool_has_cues / n_no_tool * 100, 1),
    }

    return stats
