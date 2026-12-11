from repository import REPO

EVALUATION_RECIPES = sorted(set((REPO / "examples/eval").glob("eval_*.sh")) - {REPO / "examples/eval/eval_general.sh"})


def test_the_evaluation_recipes_differ_in_their_settings_and_their_family_alone():
    # below the user-adjustable settings and outside the family's own section, the recipes are one text
    shared_texts = set()
    for recipe in EVALUATION_RECIPES:
        settings, _, body = recipe.read_text().partition("# ---- end user-adjustable ----\n")
        model_settings, _, family_and_rest = body.partition("# ---- environment family ----\n")
        family, _, launch = family_and_rest.partition("# ---- derived ----\n")
        assert settings and model_settings and family and launch, recipe.name
        shared_texts.add(model_settings + launch)

    assert len(EVALUATION_RECIPES) == 5
    assert len(shared_texts) == 1
