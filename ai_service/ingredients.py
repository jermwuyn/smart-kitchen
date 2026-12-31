"""Từ điển 262 nguyên liệu và các hàm về tên gọi, dùng chung cho mọi phần của ai_service."""
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

GOC_REPO = Path(__file__).resolve().parent.parent
FILE_TU_DIEN = GOC_REPO / "data" / "ingredients" / "master_ingredients.json"

# Các cách gọi tiếng Anh khác mà model ảnh hay dùng -> tên trong từ điển (nameEn).
TEN_ANH_KHAC = {
    "egg": "eggs", "bananas": "banana", "apples": "apple", "oranges": "orange", "carrots": "carrot",
    "lemon": "lime", "lemons": "lime", "limes": "lime", "potatoes": "potato", "tomatoes": "tomato",
    "cherry tomato": "tomato", "cherry tomatoes": "tomato", "onions": "onion", "red onion": "onion",
    "yellow onion": "onion", "white onion": "onion", "mandarin": "orange", "tangerine": "orange",
    "clementine": "orange", "bell peppers": "bell pepper", "red bell pepper": "bell pepper",
    "green bell pepper": "bell pepper", "yellow bell pepper": "bell pepper", "peppers": "bell pepper",
    "capsicum": "bell pepper", "chili pepper": "chili", "chili peppers": "chili", "red chili": "chili",
    "chilli": "chili", "chili peppers (red)": "chili", "hot pepper": "chili", "jalapeno": "chili",
    "mushroom": "button mushroom", "mushrooms": "button mushroom", "white mushroom": "button mushroom",
    "button mushrooms": "button mushroom", "shiitake mushrooms": "shiitake mushroom",
    "shiitake": "shiitake mushroom", "enoki mushrooms": "enoki mushroom", "oyster mushrooms": "oyster mushroom",
    "strawberries": "strawberry", "grape": "grapes", "green grapes": "grapes", "red grapes": "grapes",
    "avocados": "avocado", "cucumbers": "cucumber", "zucchinis": "zucchini", "courgette": "zucchini",
    "pumpkins": "pumpkin", "squash": "pumpkin", "butternut squash": "pumpkin", "sweet potatoes": "sweet potato",
    "scallion": "green onion", "scallions": "green onion", "green onions": "green onion",
    "spring onion": "green onion", "spring onions": "green onion", "leeks": "leek", "shallots": "shallot",
    "coriander": "cilantro", "beet": "beetroot", "beets": "beetroot", "beetroots": "beetroot",
    "radish": "daikon radish", "daikon": "daikon radish", "green bean": "green beans", "string beans": "green beans",
    "peas": "green peas", "pea": "green peas", "eggplants": "eggplant", "aubergine": "eggplant",
    "asparagus spears": "asparagus", "celery stalks": "celery", "celery stalk": "celery", "corn on the cob": "corn",
    "sweet corn": "corn", "romaine lettuce": "lettuce", "iceberg lettuce": "lettuce", "salad": "lettuce",
    "napa cabbage": "napa cabbage", "chinese cabbage": "napa cabbage", "bok choi": "bok choy",
    "pak choi": "bok choy", "baby spinach": "spinach", "basil": "thai basil", "mint leaves": "mint",
    "kiwis": "kiwi", "kiwifruit": "kiwi", "pineapples": "pineapple", "mangoes": "mango", "mangos": "mango",
    "coconuts": "coconut", "watermelons": "watermelon", "papayas": "papaya", "sausages": "sausage",
    "hot dog": "sausage", "hot dogs": "sausage", "bread loaf": "bread", "loaf of bread": "bread",
    "sliced bread": "bread", "baguette": "bread", "bun": "bread", "buns": "bread", "bagel": "bread",
    "cookies": "biscuits", "cookie": "biscuits", "biscuit": "biscuits", "crackers": "biscuits",
    "milk carton": "milk", "yoghurt": "yogurt", "prawn": "shrimp", "prawns": "shrimp", "clam": "clams",
    "garlic bulb": "garlic", "garlic cloves": "garlic", "ginger root": "ginger", "bitter gourd": "bitter melon",
    "mayo": "mayonnaise", "hot sauce": "chili sauce", "sriracha": "chili sauce", "noodles": "instant noodles",
    "pasta": "spaghetti", "ground beef": "minced beef", "ground pork": "minced pork", "chicken breasts": "chicken breast",
    "chicken thigh": "chicken thighs", "chicken wing": "chicken wings", "chicken legs": "chicken thighs",
    "chicken drumsticks": "chicken thighs", "peanut": "peanuts", "almond": "almonds", "cashew": "cashews",
    "white rice": "rice", "flour": "wheat flour", "all-purpose flour": "wheat flour", "bacon strips": "bacon",
    "deli meat": "ham", "cheddar cheese": "cheese", "parmesan cheese": "cheese", "mozzarella": "cheese",
    "dark chocolate bar": "dark chocolate", "chocolate": "dark chocolate", "vegetable oil": "cooking oil",
    "oil": "cooking oil", "pepper": "black pepper", "red wine": "wine", "white wine": "wine", "tamarinds": "tamarind",
    "salmon fillet": "salmon", "water morning glory": "water spinach", "morning glory": "water spinach",
    "okras": "okra", "plantain": "banana", "plantains": "banana", "beef steak": "beef", "steak": "beef",
}


@lru_cache(1)
def tu_dien():
    """{mã: thông tin nguyên liệu}, đúng thứ tự trong file."""
    return {d["canonicalKey"]: d for d in json.loads(FILE_TU_DIEN.read_text(encoding="utf-8"))}


@lru_cache(1)
def _ma_theo_ten_anh():
    m = {d["nameEn"]: k for k, d in tu_dien().items()}
    m.update({a: m[b] for a, b in TEN_ANH_KHAC.items()})
    return m


def ma_tu_ten_anh(ten):
    """'Cherry tomatoes' -> 'ing_ca_chua'. Tên lạ thì trả về None, không đoán."""
    ten = re.sub(r"\(.*?\)", "", ten.lower()).strip(" .*-\t\"'")
    bang = _ma_theo_ten_anh()
    for t in (ten, re.sub(r"^(fresh|raw|sliced|whole|ripe|green|red|white|yellow|organic|baby) ", "", ten)):
        for u in (t, t.rstrip("s"), t[:-2] if t.endswith("es") else t):
            if u in bang:
                return bang[u]
    return None


def bo_dau(s):
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    return "".join(c for c in s if not unicodedata.combining(c))


def chuan_hoa_ten(ten):
    """Đưa tên về dạng để so: không dấu, bỏ khối lượng, mã hàng, từ chỉ bao bì."""
    t = bo_dau(ten)
    t = re.sub(r"\b\d+([.,]\d+)?\s*(kgs?|grs?|g|ml|lit|l|qua|cuon|goi|hop|chai|lon|tui|cay|mieng|m)\b", " ", t)
    t = re.sub(r"\bt\d+\b|\d+", " ", t)
    t = re.sub(r"[^a-z ]", " ", t)
    t = re.sub(r"\b(kg|gr|khay|goi|hop|chai|lon|tui|bich|loc|vi|nt|ng|al|cb|xx|c p|cp|coop|vineco|vietgap|vmnk|mml|hop|lam sach|n|x|t|c|p|l)\b", " ", t)
    return " ".join(t.split()) or bo_dau(ten).strip()
