#!/usr/bin/env python3
"""
Test the model card usage examples to ensure they work correctly.
"""

print("=" * 80)
print("Testing Model Usage Examples")
print("=" * 80)

# Test 1: Pipeline usage (using local model)
print("\n[Test 1] Pipeline Usage")
print("-" * 80)
try:
    from transformers import pipeline

    model_path = "nb-bert-norne-wikiann-ner-phase5"
    print(f"Loading model from: {model_path}")

    ner = pipeline(
        "ner",
        model=model_path,
        aggregation_strategy="simple"
    )

    text = "Erna Solberg er statsminister i Norge."
    entities = ner(text)

    print(f"\nInput: {text}")
    print(f"Output: {entities}")
    print("✅ Pipeline usage works!")

except Exception as e:
    print(f"❌ Pipeline usage failed: {e}")
    import traceback
    traceback.print_exc()

# Test 2: Direct transformers usage
print("\n[Test 2] Direct Transformers Usage")
print("-" * 80)
try:
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    import torch

    model_path = "nb-bert-norne-wikiann-ner-phase5"
    print(f"Loading model and tokenizer from: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForTokenClassification.from_pretrained(model_path)

    text = "Oslo er hovedstaden i Norge."
    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        predictions = torch.argmax(outputs.logits, dim=-1)

    labels = model.config.id2label
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    print(f"\nInput: {text}")
    print("\nToken predictions:")
    for token, pred in zip(tokens, predictions[0]):
        if token not in ["[CLS]", "[SEP]", "[PAD]"]:
            print(f"  {token}: {labels[pred.item()]}")

    print("✅ Direct transformers usage works!")

except Exception as e:
    print(f"❌ Direct transformers usage failed: {e}")
    import traceback
    traceback.print_exc()

# Test 3: Check label mapping
print("\n[Test 3] Label Mapping")
print("-" * 80)
try:
    from transformers import AutoConfig

    model_path = "nb-bert-norne-wikiann-ner-phase5"
    config = AutoConfig.from_pretrained(model_path)

    print("id2label:")
    for id, label in config.id2label.items():
        print(f"  {id}: {label}")

    expected_labels = {
        0: "O",
        1: "B-LOC",
        2: "B-MISC",
        3: "B-ORG",
        4: "B-PER",
        5: "I-LOC",
        6: "I-MISC",
        7: "I-ORG",
        8: "I-PER",
    }

    if config.id2label == expected_labels:
        print("\n✅ Label mapping matches expected!")
    else:
        print("\n⚠️  Label mapping differs from expected")
        print(f"Expected: {expected_labels}")
        print(f"Got: {config.id2label}")

except Exception as e:
    print(f"❌ Label mapping check failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("Testing Complete")
print("=" * 80)
