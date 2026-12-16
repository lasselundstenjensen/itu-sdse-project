## Vial Classification
This code trains, tests, serves, and deploys a model that classifies images of vials as either good or defective. See more about this project [here](https://github.com/lasselundstenjensen/itu-sdse-project).

## Endpoints
Our model is deployed at `https://mlops-itu-jtk.blackwater-3104733f.swedencentral.azurecontainerapps.io`

One can interact with it using these endpoints:

`[GET] /health` - returns `200 {"status": "ok"}` if the model is loaded

`[POST] /invocations` or `[POST] /infer` - predicts an image given a request body holding raw image data

`[GET] /drift` - returns information about model/data drift

`[GET] /version` - returns information about the model version

## Training the model locally
To train the model locally, follow these steps:
*  Clone the repository
* Install the latest version of Dagger
* run `dagger call -m ./ci train-and-export --src=. export --path=./models` in the root folder.
* Find the trained model in the `models` folder.


## FILE STRUCTURE
```
├── az_setup.md
├── ci
│ 
├── data
├── docs
├── infra
├── Makefile
├── models
├── notebooks
├── pyproject.toml
├── README.md
├── references
├── reports
│   
├── requirements.txt
├── setup.cfg
├── src
│      
└── tests
    

```
