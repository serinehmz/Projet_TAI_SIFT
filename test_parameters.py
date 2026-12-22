 #Compares Lowe Ratio values 
from sift_detector import load_image
from feature_matching import match_object

# Load the scene
scene = load_image("Dataset/Scenes/10105-color.png")

# Two reference images
test_cases = [
   {
    "name": "Casquette Blanche",
    "path": "Dataset/Object/Casquette Blanche/175.png"
    } ,
    {
        "name": "Assiette",
        "path": "Dataset/Object/Assiette/00148.png"
    }
]

ratios = [0.65, 0.70, 0.75, 0.80]

for test in test_cases:

    reference = load_image(test["path"])

    print("\n================================")
    print("OBJECT:", test["name"])
    print("================================")

    for ratio in ratios:

        result = match_object(
            reference,
            scene,
            ratio=ratio,
            min_matches=10
        )

        print(
            f"Ratio: {ratio} | "
            f"Good matches: {result['num_good_matches']} | "
            f"Detected: {result['detected']}"
        )
