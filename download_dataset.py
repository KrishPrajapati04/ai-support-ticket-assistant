import kagglehub

# Download latest version
path = kagglehub.dataset_download("ajverse/customer-support-tickets-crm-dataset")

print("Path to dataset files:", path)