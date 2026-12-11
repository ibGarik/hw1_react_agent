"""
Модуль інструментів (tools) для кулінарного AI-асистента
«Що приготувати з продуктів на фото».

Містить 4 інструменти з валідацією вхідних даних через Pydantic v2
та локальною базою mock-даних.
"""

from typing import List
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


# ==============================================================================
# Локальні mock-дані
# ==============================================================================

MOCK_PHOTOS_DB: dict[str, list[str]] = {
    "fridge_01.jpg": [
        "яйця",
        "молоко",
        "сир твердий",
        "помідори",
        "зелень (кріп, петрушка)",
        "вершкове масло",
    ],
    "fridge_02.jpg": [
        "куряче філе",
        "вершки",
        "печериці",
        "цибуля",
        "часник",
        "спагеті",
        "пармезан",
    ],
    "table_breakfast.png": [
        "вівсянка",
        "банан",
        "мед",
        "грецький йогурт",
        "волоські горіхи",
        "яблуко",
    ],
    "fridge_03.webp": [
        "картопля",
        "морква",
        "цибуля",
        "буряк",
        "капуста",
        "томатна паста",
    ],
    "empty_fridge.jpg": [],
}

MOCK_RECIPES_DB: list[dict] = [
    {
        "name": "Омлет із сиром та помідорами",
        "ingredients": ["яйця", "молоко", "сир твердий", "помідори", "зелень", "вершкове масло"],
        "cook_time_min": 15,
        "instructions": "Збийте яйця з молоком, обсмажте помідори на вершковому маслі, залийте яєчною сумішшю, посипте тертим сиром та зеленню. Готуйте під кришкою 7–10 хвилин.",
        "allergens": ["яйця", "молочні продукти (лактоза)"],
        "diet_flags": {
            "gluten_free": True,
            "lactose_free": False,
            "vegan": False,
            "vegetarian": True,
            "nut_free": True,
        },
        "nutrition_per_serving": {
            "calories_kcal": 320,
            "protein_g": 21.0,
            "fat_g": 24.0,
            "carbs_g": 5.5,
        },
    },
    {
        "name": "Паста з куркою та печерицями у вершковому соусі",
        "ingredients": ["куряче філе", "вершки", "печериці", "цибуля", "часник", "спагеті", "пармезан"],
        "cook_time_min": 25,
        "instructions": "Відваріть спагеті. Наріжте куряче філе та печериці, обсмажте з цибулею і часником, додайте вершки та тушкуйте 8 хвилин. Змішайте зі спагеті та посипте пармезаном.",
        "allergens": ["глютен (пшениця)", "молочні продукти (лактоза)"],
        "diet_flags": {
            "gluten_free": False,
            "lactose_free": False,
            "vegan": False,
            "vegetarian": False,
            "nut_free": True,
        },
        "nutrition_per_serving": {
            "calories_kcal": 540,
            "protein_g": 34.0,
            "fat_g": 22.0,
            "carbs_g": 51.0,
        },
    },
    {
        "name": "Куряче філе з печерицями та часником на сковороді",
        "ingredients": ["куряче філе", "печериці", "цибуля", "часник"],
        "cook_time_min": 20,
        "instructions": "Обсмажте куряче філе з цибулею, часником та печерицями до золотистої скоринки, приправте спеціями.",
        "allergens": [],
        "diet_flags": {
            "gluten_free": True,
            "lactose_free": True,
            "vegan": False,
            "vegetarian": False,
            "nut_free": True,
        },
        "nutrition_per_serving": {
            "calories_kcal": 290,
            "protein_g": 36.0,
            "fat_g": 12.0,
            "carbs_g": 8.0,
        },
    },
    {
        "name": "Вівсянка з бананом, йогуртом та горіхами",
        "ingredients": ["вівсянка", "банан", "мед", "грецький йогурт", "волоські горіхи"],
        "cook_time_min": 10,
        "instructions": "Залийте вівсянку окропом або молоком на 5 хвилин, додайте нарізаний банан, грецький йогурт, мед і подрібнені волоські горіхи.",
        "allergens": ["глютен (сліди)", "молочні продукти (лактоза)", "горіхи"],
        "diet_flags": {
            "gluten_free": False,
            "lactose_free": False,
            "vegan": False,
            "vegetarian": True,
            "nut_free": False,
        },
        "nutrition_per_serving": {
            "calories_kcal": 410,
            "protein_g": 14.0,
            "fat_g": 15.0,
            "carbs_g": 56.0,
        },
    },
    {
        "name": "Салат зі свіжих помідорів із сиром та зеленню",
        "ingredients": ["помідори", "сир твердий", "зелень"],
        "cook_time_min": 10,
        "instructions": "Наріжте помідори, додайте кубики твердого сиру та подрібнену зелень, заправте за смаком.",
        "allergens": ["молочні продукти (лактоза)"],
        "diet_flags": {
            "gluten_free": True,
            "lactose_free": False,
            "vegan": False,
            "vegetarian": True,
            "nut_free": True,
        },
        "nutrition_per_serving": {
            "calories_kcal": 210,
            "protein_g": 11.0,
            "fat_g": 15.0,
            "carbs_g": 7.0,
        },
    },
    {
        "name": "Пісний овочевий борщ",
        "ingredients": ["картопля", "морква", "цибуля", "буряк", "капуста", "томатна паста"],
        "cook_time_min": 55,
        "instructions": "Відваріть картоплю з капустою, окремо протушкуйте тертий буряк, моркву та цибулю з томатною пастою, з'єднайте та варіть 15 хвилин.",
        "allergens": [],
        "diet_flags": {
            "gluten_free": True,
            "lactose_free": True,
            "vegan": True,
            "vegetarian": True,
            "nut_free": True,
        },
        "nutrition_per_serving": {
            "calories_kcal": 180,
            "protein_g": 5.0,
            "fat_g": 4.0,
            "carbs_g": 31.0,
        },
    },
]

ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
ALLOWED_RESTRICTIONS = [
    "gluten_free",
    "lactose_free",
    "vegan",
    "vegetarian",
    "nut_free",
]

RESTRICTION_LABELS_UA = {
    "gluten_free": "без глютену",
    "lactose_free": "без лактози",
    "vegan": "веганська",
    "vegetarian": "вегетаріанська",
    "nut_free": "без горіхів",
}


def _find_recipe_by_name(recipe_name: str) -> dict | None:
    """Допоміжна функція для пошуку страви за точною або частковою назвою."""
    query = recipe_name.strip().lower()
    for recipe in MOCK_RECIPES_DB:
        if recipe["name"].lower() == query:
            return recipe
    for recipe in MOCK_RECIPES_DB:
        if query in recipe["name"].lower() or recipe["name"].lower() in query:
            return recipe
    return None


# ==============================================================================
# Pydantic v2 схеми аргументів для інструментів
# ==============================================================================


class RecognizePhotoInput(BaseModel):
    """Схема вхідних даних для розпізнавання продуктів із фотографії."""

    model_config = ConfigDict(str_strip_whitespace=True)

    photo_filename: str = Field(
        ...,
        description="Назва файлу фотографії холодильника або столу з розширенням .jpg, .jpeg, .png або .webp (наприклад, 'fridge_01.jpg').",
    )

    @field_validator("photo_filename")
    @classmethod
    def validate_photo_filename(cls, value: str) -> str:
        if not value:
            raise ValueError("Назва файлу фотографії не може бути порожньою.")
        if not value.lower().endswith(ALLOWED_EXTENSIONS):
            raise ValueError(
                f"Непідтримуваний формат файлу '{value}'. Дозволені розширення: {', '.join(ALLOWED_EXTENSIONS)}."
            )
        return value


class SearchRecipesInput(BaseModel):
    """Схема вхідних даних для пошуку рецептів за інгредієнтами."""

    model_config = ConfigDict(str_strip_whitespace=True)

    ingredients: List[str] = Field(
        ...,
        description="Список наявних продуктів українською мовою (мінімум 1 продукт, кожен не коротший за 2 символи).",
    )
    max_cook_time_min: int = Field(
        default=60,
        description="Максимальний час приготування страви у хвилинах (від 5 до 240).",
    )

    @field_validator("ingredients")
    @classmethod
    def validate_ingredients(cls, value: List[str]) -> List[str]:
        if not value:
            raise ValueError("Список продуктів не може бути порожнім — вкажіть хоча б 1 продукт.")
        cleaned: List[str] = []
        for item in value:
            stripped = item.strip()
            if len(stripped) < 2:
                raise ValueError(
                    f"Назва продукту '{item}' занадто коротка (мінімум 2 символи)."
                )
            cleaned.append(stripped)
        return cleaned

    @field_validator("max_cook_time_min")
    @classmethod
    def validate_cook_time(cls, value: int) -> int:
        if value < 5 or value > 240:
            raise ValueError(
                f"Максимальний час приготування ({value} хв) має бути в межах від 5 до 240 хвилин."
            )
        return value


class CheckAllergensInput(BaseModel):
    """Схема вхідних даних для перевірки алергенів та дієтичних обмежень."""

    model_config = ConfigDict(str_strip_whitespace=True)

    recipe_name: str = Field(
        ...,
        description="Назва страви з бази рецептів, яку потрібно перевірити.",
    )
    restrictions: List[str] = Field(
        ...,
        description=(
            "Список дієтичних обмежень для перевірки. "
            "Допустимі значення: 'gluten_free', 'lactose_free', 'vegan', 'vegetarian', 'nut_free'."
        ),
    )

    @field_validator("recipe_name")
    @classmethod
    def validate_recipe_name(cls, value: str) -> str:
        if not value:
            raise ValueError("Назва страви не може бути порожньою.")
        return value

    @field_validator("restrictions")
    @classmethod
    def validate_restrictions(cls, value: List[str]) -> List[str]:
        cleaned: List[str] = []
        for item in value:
            norm = item.strip()
            if norm not in ALLOWED_RESTRICTIONS:
                raise ValueError(
                    f"Недопустиме дієтичне обмеження '{item}'. Допустимі значення: {', '.join(ALLOWED_RESTRICTIONS)}."
                )
            cleaned.append(norm)
        return cleaned


class CalculateNutritionInput(BaseModel):
    """Схема вхідних даних для розрахунку калорійності та БЖВ страви."""

    model_config = ConfigDict(str_strip_whitespace=True)

    recipe_name: str = Field(
        ...,
        description="Назва страви з бази рецептів для розрахунку харчової цінності.",
    )
    servings: int = Field(
        default=1,
        description="Кількість порцій для розрахунку (від 1 до 12).",
    )

    @field_validator("recipe_name")
    @classmethod
    def validate_recipe_name(cls, value: str) -> str:
        if not value:
            raise ValueError("Назва страви не може бути порожньою.")
        return value

    @field_validator("servings")
    @classmethod
    def validate_servings(cls, value: int) -> int:
        if value < 1 or value > 12:
            raise ValueError(
                f"Кількість порцій ({value}) має бути в межах від 1 до 12."
            )
        return value


# ==============================================================================
# Інструменти LangChain (@tool)
# ==============================================================================


@tool(args_schema=RecognizePhotoInput)
def recognize_ingredients_from_photo(photo_filename: str) -> str:
    """Розпізнає перелік продуктів на фотографії холодильника або столу за назвою файлу.

    Викликай цей інструмент першим, коли користувач згадує фотографію або назву
    файлу зображення (наприклад, fridge_01.jpg, fridge_02.jpg, table_breakfast.png)
    і хоче дізнатися, які продукти є в наявності або що з них приготувати.
    """
    filename_key = photo_filename.strip().lower()
    matched_key = next(
        (key for key in MOCK_PHOTOS_DB if key.lower() == filename_key), None
    )
    if matched_key is None:
        available = ", ".join(MOCK_PHOTOS_DB.keys())
        return (
            f"Фотографію '{photo_filename}' не знайдено в локальній базі зображень. "
            f"Доступні тестові фото: {available}."
        )

    ingredients = MOCK_PHOTOS_DB[matched_key]
    if not ingredients:
        return (
            f"На фото '{matched_key}' холодильник порожній — жодного продукту не виявлено."
        )

    return (
        f"На фото '{matched_key}' розпізнано такі продукти: "
        + ", ".join(ingredients)
        + "."
    )


@tool(args_schema=SearchRecipesInput)
def search_recipes_by_ingredients(
    ingredients: List[str], max_cook_time_min: int = 60
) -> str:
    """Шукає рецепти страв у локальній базі за списком наявних продуктів і максимальним часом приготування.

    Викликай цей інструмент після того, як стали відомі наявні продукти (від користувача
    або через recognize_ingredients_from_photo), щоб підібрати відповідні страви
    в межах заданого часу приготування (за замовчуванням до 60 хвилин).
    """
    normalized_input = [item.strip().lower() for item in ingredients]
    matched_recipes: list[tuple[int, dict]] = []

    for recipe in MOCK_RECIPES_DB:
        if recipe["cook_time_min"] > max_cook_time_min:
            continue
        recipe_ings = [ing.lower() for ing in recipe["ingredients"]]
        overlap_count = sum(
            1
            for r_ing in recipe_ings
            if any(u_ing in r_ing or r_ing in u_ing for u_ing in normalized_input)
        )
        if overlap_count > 0:
            matched_recipes.append((overlap_count, recipe))

    if not matched_recipes:
        return (
            f"На жаль, за продуктами ({', '.join(ingredients)}) та часом приготування "
            f"до {max_cook_time_min} хв підхожих рецептів не знайдено."
        )

    matched_recipes.sort(key=lambda item: (-item[0], item[1]["cook_time_min"]))
    lines = [
        f"Знайдено рецептів (до {max_cook_time_min} хв): {len(matched_recipes)}:"
    ]
    for idx, (overlap, recipe) in enumerate(matched_recipes, start=1):
        lines.append(
            f"{idx}. {recipe['name']} (час: {recipe['cook_time_min']} хв, "
            f"збіг інгредієнтів: {overlap}/{len(recipe['ingredients'])}). "
            f"Інгредієнти: {', '.join(recipe['ingredients'])}. "
            f"Приготування: {recipe['instructions']}"
        )
    return "\n".join(lines)


@tool(args_schema=CheckAllergensInput)
def check_allergens_and_diet(recipe_name: str, restrictions: List[str]) -> str:
    """Перевіряє обрану страву на наявність алергенів та відповідність дієтичним обмеженням.

    Викликай цей інструмент, коли потрібно перевірити конкретну страву на вміст
    алергенів або відповідність дієтам: gluten_free, lactose_free, vegan, vegetarian, nut_free.
    """
    recipe = _find_recipe_by_name(recipe_name)
    if recipe is None:
        return f"Страву '{recipe_name}' не знайдено в базі рецептів для перевірки алергенів."

    allergens_str = (
        ", ".join(recipe["allergens"]) if recipe["allergens"] else "відсутні"
    )
    if not restrictions:
        return (
            f"Страва '{recipe['name']}': основні алергени — {allergens_str}. "
            "Додаткові дієтичні обмеження не вказані."
        )

    results = []
    all_ok = True
    for restriction in restrictions:
        is_compliant = recipe["diet_flags"].get(restriction, False)
        label_ua = RESTRICTION_LABELS_UA.get(restriction, restriction)
        status = "відповідає" if is_compliant else "НЕ відповідає"
        if not is_compliant:
            all_ok = False
        results.append(f"{restriction} ({label_ua}): {status}")

    summary = (
        "Страва повністю підходить за вказаними обмеженнями."
        if all_ok
        else "Увага: страва не відповідає одному або кільком дієтичним обмеженням."
    )
    return (
        f"Перевірка страви '{recipe['name']}':\n"
        f"- Виявлені алергени: {allergens_str}\n"
        f"- Дієтичні обмеження: {'; '.join(results)}\n"
        f"- Висновок: {summary}"
    )


@tool(args_schema=CalculateNutritionInput)
def calculate_dish_nutrition(recipe_name: str, servings: int = 1) -> str:
    """Розраховує калорійність (ккал) та БЖВ (білки, жири, вуглеводи) для страви на вказану кількість порцій.

    Викликай цей інструмент, коли користувач запитує про калорійність, БЖВ або
    поживну цінність страви для 1 або кількох порцій (від 1 до 12).
    """
    recipe = _find_recipe_by_name(recipe_name)
    if recipe is None:
        return f"Страву '{recipe_name}' не знайдено в базі рецептів для розрахунку калорійності."

    base = recipe["nutrition_per_serving"]
    total_kcal = round(base["calories_kcal"] * servings, 1)
    total_protein = round(base["protein_g"] * servings, 1)
    total_fat = round(base["fat_g"] * servings, 1)
    total_carbs = round(base["carbs_g"] * servings, 1)

    return (
        f"Харчова цінність страви '{recipe['name']}' на {servings} порц.:\n"
        f"- Калорійність: {total_kcal} ккал\n"
        f"- Білки: {total_protein} г\n"
        f"- Жири: {total_fat} г\n"
        f"- Вуглеводи: {total_carbs} г"
    )


ALL_TOOLS = [
    recognize_ingredients_from_photo,
    search_recipes_by_ingredients,
    check_allergens_and_diet,
    calculate_dish_nutrition,
]


# ==============================================================================
# Демонстрація та unit-тести інструментів
# ==============================================================================

if __name__ == "__main__":
    print("=== Демонстрація та тестування інструментів (tools.py) ===\n")

    # 1. Успішні виклики
    print("1) Успішні виклики:")
    res1 = recognize_ingredients_from_photo.invoke({"photo_filename": "fridge_01.jpg"})
    print(f"  [recognize_ingredients_from_photo] -> {res1}")
    assert "яйця" in res1

    res2 = search_recipes_by_ingredients.invoke(
        {"ingredients": ["яйця", "молоко", "помідори"], "max_cook_time_min": 20}
    )
    print(f"  [search_recipes_by_ingredients] -> {res2.splitlines()[0]}")
    assert "Омлет" in res2

    res3 = check_allergens_and_diet.invoke(
        {
            "recipe_name": "Омлет із сиром та помідорами",
            "restrictions": ["gluten_free", "lactose_free"],
        }
    )
    print(f"  [check_allergens_and_diet] -> {res3.splitlines()[0]}")
    assert "НЕ відповідає" in res3

    res4 = calculate_dish_nutrition.invoke(
        {"recipe_name": "Омлет із сиром та помідорами", "servings": 2}
    )
    print(f"  [calculate_dish_nutrition] -> {res4.splitlines()[0]} | 640 ккал")
    assert "640" in res4

    # 2. Некоректні дані — перевірка валідації Pydantic v2
    print("\n2) Перевірка помилок валідації Pydantic v2:")

    invalid_cases = [
        (
            "recognize_ingredients_from_photo (невірне розширення .bmp)",
            recognize_ingredients_from_photo,
            {"photo_filename": "fridge_01.bmp"},
        ),
        (
            "recognize_ingredients_from_photo (порожній рядок)",
            recognize_ingredients_from_photo,
            {"photo_filename": "   "},
        ),
        (
            "search_recipes_by_ingredients (порожній список)",
            search_recipes_by_ingredients,
            {"ingredients": [], "max_cook_time_min": 30},
        ),
        (
            "search_recipes_by_ingredients (короткий продукт + час > 240)",
            search_recipes_by_ingredients,
            {"ingredients": ["а"], "max_cook_time_min": 300},
        ),
        (
            "check_allergens_and_diet (недопустиме обмеження)",
            check_allergens_and_diet,
            {"recipe_name": "Омлет із сиром та помідорами", "restrictions": ["keto"]},
        ),
        (
            "calculate_dish_nutrition (кількість порцій = 15)",
            calculate_dish_nutrition,
            {"recipe_name": "Омлет із сиром та помідорами", "servings": 15},
        ),
    ]

    for label, tool_obj, payload in invalid_cases:
        try:
            tool_obj.invoke(payload)
            raise AssertionError(f"Очікувалась помилка валідації для: {label}")
        except ValidationError as exc:
            first_msg = exc.errors()[0]["msg"]
            print(f"  [OK: спіймано ValidationError] {label} -> {first_msg}")

    print("\nУсі unit-тести інструментів успішно пройдено!")
