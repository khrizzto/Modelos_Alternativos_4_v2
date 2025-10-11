from roboflow import Roboflow

rf = Roboflow(api_key="ItyCLlVn7rkzAAMdWguz")
project = rf.workspace("fallout").project("fallout-cuzun")
version = project.version(1)
dataset = version.download("yolov12")
