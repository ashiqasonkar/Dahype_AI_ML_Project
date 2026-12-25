import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer

#model1:popularity based recommender

# Read the ratings dataset
ratings = pd.read_csv("ml-latest-small/ratings.csv")
# Count unique users
total_users = ratings["userId"].nunique()
# Count unique movies
total_movies = ratings["movieId"].nunique()
#spliting data for training and testing
train_data, test_data = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)

train_movies = set(train_data["movieId"])
test_movies = set(test_data["movieId"])

# Count interactions for each movie
movie_popularity = train_data.groupby("movieId")["userId"].nunique()

# Sort movies by popularity
movie_popularity = movie_popularity.sort_values(ascending=False)

def popular_recommendations(user_id, n=10):

    # Find movies already rated by this user
    watched_movies = train_data[
        train_data["userId"] == user_id
    ]["movieId"]

    # Remove already rated movies
    recommendations = movie_popularity[
        ~movie_popularity.index.isin(watched_movies)
    ]

    # Return top n recommendations
    return recommendations.head(n)

# Evaluate popularity-based recommender

precisions = []
recalls = []

for user_id in test_data["userId"].unique():

    # Get actual movies in test data
    actual_movies = set(
        test_data[test_data["userId"] == user_id]["movieId"]
    )

    # Get 10 recommended movies
    recommended_movies = set(
        popular_recommendations(user_id, 10).index
    )

    # Find common movies
    hits = actual_movies.intersection(recommended_movies)

    # Calculate precision and recall
    precision = len(hits) / 10
    recall = len(hits) / len(actual_movies)

    precisions.append(precision)
    recalls.append(recall)


# Calculate average performance
precision_pop = sum(precisions) / len(precisions)
recall_pop = sum(recalls) / len(recalls)

#new user cold start problem
def recommend_for_new_user(n=10):

    # Get the most popular movies
    recommendations = movie_popularity.head(n)

    # Convert Series into DataFrame
    recommendations = recommendations.rename(
        "popularity"
    ).reset_index()

    # Add movie titles and genres
    recommendations = recommendations.merge(
        movies,
        on="movieId",
        how="left"
    )

    return recommendations[["title", "genres", "popularity"]]


#model2:User-Based Collaborative Filtering

# Create user-movie interaction matrix
user_item_matrix = train_data.pivot_table(
    index="userId",
    columns="movieId",
    values="rating",
    aggfunc="count",
    fill_value=0
)

# Convert all interactions into binary values
#binary interaction data
user_item_matrix = (user_item_matrix > 0).astype(int)

# Calculate similarity between users
user_similarity = cosine_similarity(user_item_matrix)

#n movies, consider top k similar users
def collaborative_recommendations(user_id, n=10, k=20):

    # Find the user's position in the matrix
    user_index = user_item_matrix.index.get_loc(user_id)

    # Get similarity scores for this user
    similarities = user_similarity[user_index].copy()

    # Exclude the user themselves
    similarities[user_index] = 0

    # Consider only users with positive similarity
    similar_users = np.where(similarities > 0)[0]

    # Sort them by similarity, highest first
    top_users = similar_users[
    np.argsort(similarities[similar_users])[::-1]
    ][:k]

    # Get similarity scores of those users
    top_similarities = similarities[top_users]

    # Get their interaction data
    neighbor_data = user_item_matrix.iloc[top_users]

    # Calculate recommendation scores
    scores = neighbor_data.T.dot(top_similarities)
    # Keep only movies with a positive recommendation score
    scores = scores[scores > 0]

    # Remove movies already interacted with by target user
    already_joined = user_item_matrix.loc[user_id]

    scores = scores[already_joined == 0]

    # Sort by recommendation score
    recommendations = scores.sort_values(ascending=False)

    return recommendations.head(n)

# Evaluate collaborative filtering model

precisions_cf = []
recalls_cf = []

for user_id in test_data["userId"].unique():

    # Get actual movies from test data
    actual_movies = set(
        test_data[test_data["userId"] == user_id]["movieId"]
    )

    # Get recommended movies
    recommended_movies = set(
        collaborative_recommendations(user_id, n=10, k=20).index
    )

    # Find common movies
    hits = actual_movies.intersection(recommended_movies)

    # Calculate precision and recall
    precision = len(hits) / 10
    recall = len(hits) / len(actual_movies)

    precisions_cf.append(precision)
    recalls_cf.append(recall)

# Calculate average performance
precision_cf = sum(precisions_cf) / len(precisions_cf)
recall_cf = sum(recalls_cf) / len(recalls_cf)

#movies that appears in test data but not in training data  
#drawback for collaborative filtering
unseen_test_movies = test_movies - train_movies
total_test_movies = len(test_movies)
unseen_percentage = (
    len(unseen_test_movies) / total_test_movies
) * 100

# Load movie information
movies = pd.read_csv("ml-latest-small/movies.csv")

# Generate recommendations for User 1
user1_recommendations = collaborative_recommendations(1)

# Convert recommendation Series into a DataFrame
user1_recommendations = user1_recommendations.rename(
    "score"
).reset_index()

# Connect recommendations with movie information
user1_recommendations = user1_recommendations.merge(
    movies,
    on="movieId",
    how="left"
)


# Content-Based Recommendation System

#new item cold-start problem
# Convert genre strings into lists
movies["genre_list"] = movies["genres"].apply(
    lambda x: x.split("|")
)

# Convert genres into binary numerical features
mlb = MultiLabelBinarizer()

genre_matrix = mlb.fit_transform(movies["genre_list"])

# Create a DataFrame from the genre matrix
movie_genre_features = pd.DataFrame(
    genre_matrix,
    columns=mlb.classes_,
    index=movies["movieId"]
)

# Attach genre information to each user's training interactions
train_movie_genres = train_data[["userId", "movieId"]].merge(
    movie_genre_features,
    left_on="movieId",
    right_index=True,
    how="inner"
)

# Calculate each user's average interest in each genre
user_profiles = train_movie_genres.groupby("userId")[
    list(mlb.classes_)
].mean()

def content_based_recommendations(user_id, n=10):

    # Get the user's interest profile
    user_profile = user_profiles.loc[[user_id]]

    # Compare the user's interests with all movies
    similarity_scores = cosine_similarity(
        user_profile,
        genre_matrix
    ).flatten()

    # Create a DataFrame of movie IDs and similarity scores
    recommendations = pd.DataFrame({
        "movieId": movies["movieId"],
        "similarity": similarity_scores
    })

    # Get movies already interacted with by this user
    already_joined = train_data[
        train_data["userId"] == user_id
    ]["movieId"]

    # Remove movies already interacted with
    recommendations = recommendations[
        ~recommendations["movieId"].isin(already_joined)
    ]

    # Sort by similarity
    recommendations = recommendations.sort_values(
        by="similarity",
        ascending=False
    )

    # Add movie titles and genres
    recommendations = recommendations.merge(
        movies,
        on="movieId",
        how="left"
    )

    return recommendations[
    ["movieId", "title", "genres", "similarity"]
    ].head(n)


#checking content based filtering for a new user

# Define the categories of our new Sphere
new_sphere_genres = ["Action", "Adventure"]

# Convert the new Sphere's genres into numerical features
new_sphere_vector = mlb.transform([new_sphere_genres])

# Compare every user's interest profile with the new Sphere
similarity_scores = cosine_similarity(
    user_profiles,
    new_sphere_vector
).flatten()

# Create a DataFrame of users and their similarity scores
user_recommendations = pd.DataFrame({
    "userId": user_profiles.index,
    "similarity": similarity_scores
})

# Sort users by similarity
user_recommendations = user_recommendations.sort_values(
    by="similarity",
    ascending=False
)
print("\nContent-Based Filtering \n")
print("Top users for the new Action-Adventure Sphere:")
print(user_recommendations.head(10))

# Evaluate content-based recommendation model

precisions_content = []
recalls_content = []

for user_id in test_data["userId"].unique():

    actual_movies = set(
        test_data[test_data["userId"] == user_id]["movieId"]
    )

    # Get recommended movie titles
    recommended_titles = content_based_recommendations(
        user_id, 10
    )["title"]

    # Convert recommended titles into movie IDs
    recommended_movies = set(
        movies[movies["title"].isin(recommended_titles)]["movieId"]
    )

    hits = actual_movies.intersection(recommended_movies)

    precision = len(hits) / 10
    recall = len(hits) / len(actual_movies)

    precisions_content.append(precision)
    recalls_content.append(recall)

precision_content = sum(precisions_content) / len(precisions_content)
recall_content = sum(recalls_content) / len(recalls_content)

print("\nContent-Based Filtering Results")
print("Precision@10:", precision_content)
print("Recall@10:", recall_content)

#friend based recommendation(not on the whole data set)
#we create a friends network
# Simulate a friend network
friend_network = {
    1: [2, 3, 4, 5],
    2: [1, 3, 6],
    3: [1, 2, 4],
    4: [1, 3, 5],
    5: [1, 4, 6]
}

def friend_recommendations(user_id, n=10):

    # Get the user's friends
    friends = friend_network[user_id]

    # Get all movies interacted with by those friends
    friends_movies = train_data[
        train_data["userId"].isin(friends)
    ]

    # Count how many friends interacted with each movie
    movie_scores = friends_movies.groupby("movieId")[
        "userId"
    ].nunique()

    # Get movies already interacted with by the target user
    already_joined = train_data[
        train_data["userId"] == user_id
    ]["movieId"]

    # Remove movies the user has already interacted with
    movie_scores = movie_scores[
        ~movie_scores.index.isin(already_joined)
    ]

    # Recommend movies joined by the largest number of friends
    return movie_scores.sort_values(
        ascending=False
    ).head(n)

# Get recommendations for User 1 based on what their friends interact with
user1_friend_recommendations = friend_recommendations(1, 10)

# Convert the Series into a DataFrame
user1_friend_recommendations = user1_friend_recommendations.rename(
    "friend_score"
).reset_index()

# Add movie titles and genres
user1_friend_recommendations = user1_friend_recommendations.merge(
    movies,
    on="movieId",
    how="left"
)

# Display final recommendations
print("\nFriends-based Recommendations\n")
print("Friends-based movie recommendations for User 1:")
print(
    user1_friend_recommendations[
        ["title", "genres", "friend_score"]
    ]
)

#Evaluate the friends-based recommendation model
precisions_friends = []
recalls_friends = []

# Evaluate users for whom we created a friend network
for user_id in friend_network:

    # Movies the user actually interacted with in test data
    actual_movies = set(
        test_data[test_data["userId"] == user_id]["movieId"]
    )

    # Movies recommended by friends-based model
    recommended_movies = set(
        friend_recommendations(user_id, 10).index
    )

    # Find correctly recommended movies
    hits = actual_movies.intersection(recommended_movies)

    # Calculate precision and recall
    precision = len(hits) / 10

    if len(actual_movies) > 0:
        recall = len(hits) / len(actual_movies)
    else:
        recall = 0

    precisions_friends.append(precision)
    recalls_friends.append(recall)

# Calculate average scores
precision_friends = sum(precisions_friends) / len(precisions_friends)
recall_friends = sum(recalls_friends) / len(recalls_friends)

print("\nFriends-based Recommendations results:")
print("Friends-based Precision@10:", precision_friends)
print("Friends-based Recall@10:", recall_friends)

#hybrid recommendation model
#we merge content based filtering and collaborative filtering recommendation 

def hybrid_recommendations(user_id, n=10):

    # Step 1: Get Collaborative Filtering recommendations
    cf_scores = collaborative_recommendations(user_id, n=100)

    # Step 2: Get Content-Based recommendations
    content_results = content_based_recommendations(user_id, n=100)

    content_scores = content_results.set_index("movieId")["similarity"]

    # Step 3: Combine the scores
    hybrid = pd.DataFrame({
        "cf_score": cf_scores,
        "content_score": content_scores
    }).fillna(0)

    # Step 4: Normalize the scores
    for column in ["cf_score", "content_score"]:

        min_score = hybrid[column].min()
        max_score = hybrid[column].max()

        if max_score > min_score:
            hybrid[column] = (
                (hybrid[column] - min_score) /
                (max_score - min_score)
            )

        else:
            hybrid[column] = 0

    # Step 5: Calculate the hybrid score
    hybrid["hybrid_score"] = (
        0.8 * hybrid["cf_score"] +
        0.2 * hybrid["content_score"]
    )

    # Step 6: Select the top N movies
    hybrid = hybrid.sort_values(
        by="hybrid_score",
        ascending=False
    ).head(n)

    # Step 7: Add movie titles and genres
    hybrid = hybrid.reset_index().merge(
        movies,
        on="movieId",
        how="left"
    )

    return hybrid[
        ["movieId", "title", "genres", "hybrid_score"]
    ]
print("\nHybrid Recommendations\n")
print("Hybrid Recommendations for User 1:")
print(hybrid_recommendations(1, 10))

# Evaluate Hybrid Recommendation Model

precisions_hybrid = []
recalls_hybrid = []

for user_id in test_data["userId"].unique():

    actual_movies = set(
        test_data[test_data["userId"] == user_id]["movieId"]
    )

    recommended_movies = set(
        hybrid_recommendations(user_id, 10)["movieId"]
    )

    hits = actual_movies.intersection(recommended_movies)

    precision = len(hits) / 10
    recall = len(hits) / len(actual_movies)

    precisions_hybrid.append(precision)
    recalls_hybrid.append(recall)

precision_hybrid = sum(precisions_hybrid) / len(precisions_hybrid)
recall_hybrid = sum(recalls_hybrid) / len(recalls_hybrid)

print("\nHybrid Model Results")
print("Precision@10:", precision_hybrid)
print("Recall@10:", recall_hybrid)

#to see working of popularity based recommendationa and collaborative filtering
def recommend(user_id=None, n=10):

    # If this is a brand-new user
    if user_id is None or user_id not in user_item_matrix.index:
        return recommend_for_new_user(n)

    # Otherwise, use collaborative filtering
    recommendations = collaborative_recommendations(
        user_id,
        n
    )

    # Convert movie IDs into titles
    recommendations = recommendations.rename(
        "score"
    ).reset_index()

    recommendations = recommendations.merge(
        movies,
        on="movieId",
        how="left"
    )

    return recommendations[["title", "genres", "score"]]

print("\nCollaborative filtering recommendation\n")
print("Recommendations for an existing user:")
print(recommend(1, 10))

print("Collaborative Filtering Results")
print("Precision@10:", precision_cf)
print("Recall@10:", recall_cf)

print("\nPolularity based recommendation\n")
print("Recommendations for a new user:")
print(recommend(None, 10))

print("Popularity Model Results")
print("Precision@10:", precision_pop)
print("Recall@10:", recall_pop)

#evaluation metrics of all models
comparison = pd.DataFrame({
    "Model": [
        "Popularity-Based",
        "User-Based Collaborative Filtering",
        "Content-Based Filtering",
        "Friends-Based",
        "Hybrid"
    ],

    "Precision@10": [
        precision_pop,
        precision_cf,
        precision_content,
        precision_friends,
        precision_hybrid
    ],

    "Recall@10": [
        recall_pop,
        recall_cf,
        recall_content,
        recall_friends,
        recall_hybrid
    ]
})

print("\nModel Performance Comparison:")
print(comparison)

# Save model performance comparison
comparison.to_csv("model_comparison.csv", index=False)

# Save recommendations for an existing user
recommend(1, 10).to_csv(
    "user1_recommendations.csv",
    index=False
)

# Save recommendations for a new user
recommend_for_new_user(10).to_csv(
    "new_user_recommendations.csv",
    index=False
)

# Save friends-based recommendations
user1_friend_recommendations.to_csv(
    "friends_recommendations.csv",
    index=False
)

# Save hybrid recommendations
hybrid_recommendations(1, 10).to_csv(
    "hybrid_recommendations.csv",
    index=False
)

print("\nAll project results saved successfully!")































































































