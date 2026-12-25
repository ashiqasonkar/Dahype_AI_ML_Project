# Task 1: Understanding Twitter/X's Recommendation Algorithm

While exploring Twitter/X's open-source recommendation algorithm on GitHub, I learned that its For You feed does more than just show the latest posts. It uses a recommendation process to decide which posts might be interesting to each user.

The process starts with *candidate generation*, where posts are collected from both accounts a user follows (in-network) and accounts they don't follow (out-of-network). The system also looks at user activities like likes, replies, clicks and profile visits to understand their interests. It uses user-post interactions and embeddings to find connections and discover other posts that a user might like.

After this, machine learning models like the *Light Ranker and Heavy Ranker* help score and rank the posts based on how relevant they might be. Finally, the *Home Mixer* puts together the selected posts, removes duplicates and helps maintain a variety of content in the feed.

Through this exploration, I got a better idea of how user activity, relationships and machine learning work together to make recommendations. I could also connect some of these ideas to my project, especially collaborative filtering, user-item interactions and hybrid recommendations.

# Sources
1. [X Recommendation Algorithm – Official GitHub Repository](https://github.com/twitter/the-algorithm)
2. AI Assistance: ChatGPT was used to help understand the recommendation algorithm and simplify the technical concepts.